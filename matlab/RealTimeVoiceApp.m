classdef RealTimeVoiceApp < matlab.apps.AppBase
    % Realtime voice app with switchable gender decision:
    % - Final decision AFTER file finishes playing (or when Stop clicked)
    % - Method switch: "机器学习" (ML) vs "基频F0"
    % - ML path matches training: MFCC(+Δ,+ΔΔ) + (optional) 10-dim pitch stats, std, SVM
    % - Unified F0 logic across display, ML fallback, and pitch stats

    properties (Access = public)
        UIFigure            matlab.ui.Figure
        StartButton         matlab.ui.control.Button
        StopButton          matlab.ui.control.Button

        DeviceDropDownLabel matlab.ui.control.Label
        DeviceDropDown      matlab.ui.control.DropDown
        RefreshButton       matlab.ui.control.Button

        NameLabel           matlab.ui.control.Label
        IDLabel             matlab.ui.control.Label
        DateLabel           matlab.ui.control.Label
        StatusLabel         matlab.ui.control.Label
        F0Label             matlab.ui.control.Label
        GenderLabel         matlab.ui.control.Label

        UIAxesTime          matlab.ui.control.UIAxes
        UIAxesFreq          matlab.ui.control.UIAxes
        UIAxesSpec          matlab.ui.control.UIAxes

        ThresholdEditFieldLabel matlab.ui.control.Label
        ThresholdEditField  matlab.ui.control.NumericEditField

        FileEditField       matlab.ui.control.EditField
        FileBrowseButton    matlab.ui.control.Button
        FilePlayButton      matlab.ui.control.Button
        OutputInfoLabel     matlab.ui.control.Label
        TestBeepButton      matlab.ui.control.Button

        % 判定方法切换
        MethodDropDownLabel matlab.ui.control.Label
        MethodDropDown      matlab.ui.control.DropDown
    end

    properties (Access = private)
        % Audio IO
        adr
        fs = 16000
        frameLen = 1024
        hopLen   = 512
        NFFT     = 2048
        win
        fAxis

        % Rolling buffer
        windowSec = 5
        ringBuf
        ringPtr = 1

        % F0 smoothing (display only)
        f0MedianWindow = 15
        f0Hist
        f0HistPtr = 1
        f0HistFilled = false

        % Timer
        timerObj

        % File playback
        useFile = false
        fileData
        fileFs = 16000
        filePlayer
        fileIdx = 1

        % Multi-frame ticking & FPS
        tickFrames = 2
        t0 = []
        targetFPS = 30
        targetSpecFPS = 10
        lastPlotT = 0
        lastSpecT = 0

        % ===== ML classifier (MATLAB model) =====
        cls          % struct loaded from gender_svm.mat
        afePred      % audioFeatureExtractor aligned to model
        useML = false

        % ==== ML decision strategy & thresholds ====
        mlStrategy   = "双指标"   % "多数投票" | "均值" | "双指标"
        mlThr        = 0.50
        mlFemaleBias = 0.80       % make it harder to misclassify female as male

        % ==== F0 guard for near-boundary ====
        f0GuardBand  = 0.05       % |meanP - 0.5| <= 0.05 => near boundary
        f0GuardHz    = 180        % if F0 median >= this, prefer female

        % 判定方法选择
        methodChoice = "机器学习"  % or "基频F0"

        % ==== Unified F0 params (used everywhere) ====
        f0WinSec = 0.040          % 40 ms window
        f0HopSec = 0.010          % 10 ms hop
        f0Range  = [60 340]       % wider upper bound for higher-pitch females/children
        f0MinVoicedRMSdB = -35    % relative frame RMS gate vs whole-signal RMS (dB)
    end

    %% ========== UI & INIT ==========
    methods (Access = private)
        function p = computePitchStats(app, x, fs)
            % 10-dim F0 statistics aligned with training, now using unified F0 logic
            [f0, mask] = app.getF0Track(x, fs);
            if ~any(mask)
                p = single(zeros(1,10)); return;
            end
            f0v = max(f0(mask), 1);
            lf0 = log(f0v);
            pvo = nnz(mask) / max(1, numel(f0));

            % Strength is not guaranteed across MATLAB versions; fill zeros
            mStr = 0; sStr = 0;

            p = single([ ...
                mean(lf0), std(lf0), median(lf0), ...
                prctile(lf0,25), prctile(lf0,75), ...
                min(lf0), max(lf0), pvo, mStr, sStr ]);
        end

        function createUI(app)
            app.UIFigure = uifigure('Name','Voice Gender Decision (Final after playback)','Position',[100 100 1200 720]);

            % Top info
            app.NameLabel = uilabel(app.UIFigure,'Text','姓名: 示例用户','FontWeight','bold','Position',[20 680 200 22]);
            app.IDLabel   = uilabel(app.UIFigure,'Text','学号: 20250000','FontWeight','bold','Position',[220 680 220 22]);
            app.DateLabel = uilabel(app.UIFigure,'Text', "日期: " + datestr(datetime('today'),'yyyy-mm-dd'), ...
                'FontWeight','bold','Position',[460 680 220 22]);

            % Input device row
            app.DeviceDropDownLabel = uilabel(app.UIFigure,'Text','输入设备:','Position',[20 640 70 22]);
            app.DeviceDropDown = uidropdown(app.UIFigure,'Items',{'加载中...'},'Position',[95 640 220 22], ...
                'ValueChangedFcn',@(src,evt)app.onDeviceChange());
            app.RefreshButton = uibutton(app.UIFigure,'Text','刷新输入','Position',[325 636 90 30], ...
                'ButtonPushedFcn',@app.refreshDevices);

            % Control row
            app.StartButton = uibutton(app.UIFigure,'Text','开始采集/播放','Position',[20 600 120 30], ...
                'ButtonPushedFcn',@app.startAcq);
            app.StopButton  = uibutton(app.UIFigure,'Text','停止','Position',[150 600 80 30], ...
                'ButtonPushedFcn',@app.stopAcq);

            app.ThresholdEditFieldLabel = uilabel(app.UIFigure,'Text','基频法阈值F0(Hz):','Position',[250 604 120 22]);
            app.ThresholdEditField = uieditfield(app.UIFigure,'numeric','Position',[370 602 80 26],'Value',165,'Limits',[100 300]);

            % 判定方法
            app.MethodDropDownLabel = uilabel(app.UIFigure,'Text','判定方法:','Position',[470 604 60 22]);
            app.MethodDropDown = uidropdown(app.UIFigure,'Items',{'机器学习','基频F0'}, ...
                'Value','机器学习','Position',[535 602 120 26], ...
                'ValueChangedFcn',@(s,e) app.onMethodChange());

            app.StatusLabel = uilabel(app.UIFigure,'Text','状态: 就绪 (未加载模型)','FontColor',[0.2 0.5 0.2],'Position',[670 604 500 22]);

            % File widgets
            app.FileEditField = uieditfield(app.UIFigure,'text','Editable','off','Position',[20 560 380 24],'Placeholder','未选择音频文件');
            app.FileBrowseButton = uibutton(app.UIFigure,'Text','选择音频','Position',[410 558 90 28], ...
                'ButtonPushedFcn',@app.onBrowseFile);
            app.FilePlayButton = uibutton(app.UIFigure,'Text','播放文件','Position',[510 558 90 28], ...
                'ButtonPushedFcn',@app.onPlayFile);

            % Output info
            app.OutputInfoLabel = uilabel(app.UIFigure,'Text','输出设备: 系统默认(audioplayer)','Position',[620 560 260 22]);
            app.TestBeepButton = uibutton(app.UIFigure,'Text','测试铃声','Position',[890 556 90 28], ...
                'ButtonPushedFcn',@app.onTestBeep);

            % Info labels
            app.F0Label = uilabel(app.UIFigure,'Text','F0 当前: -- | 平滑: --','Position',[20 525 300 22],'FontWeight','bold');
            app.GenderLabel = uilabel(app.UIFigure,'Text','性别判定: （等待音频播放完毕）','Position',[330 525 520 22],'FontWeight','bold','FontColor',[0.25 0.25 0.25]);

            % Axes
            app.UIAxesTime = uiaxes(app.UIFigure,'Position',[20 320 1160 190]);
            title(app.UIAxesTime,'时域波形(最近5秒)'); xlabel(app.UIAxesTime,'时间 (s)'); ylabel(app.UIAxesTime,'幅值'); grid(app.UIAxesTime,'on');

            app.UIAxesFreq = uiaxes(app.UIFigure,'Position',[20 220 1160 90]);
            title(app.UIAxesFreq,'幅度谱(当前帧)'); xlabel(app.UIAxesFreq,'频率 (Hz)'); ylabel(app.UIAxesFreq,'幅度 (dB)'); grid(app.UIAxesFreq,'on');

            app.UIAxesSpec = uiaxes(app.UIFigure,'Position',[20 20 1160 180]);
            title(app.UIAxesSpec,'时频图(谱图, dB)'); xlabel(app.UIAxesSpec,'时间 (s)'); ylabel(app.UIAxesSpec,'频率 (Hz)');
        end

        function initAudio(app)
            % Input device list
            try
                tmp = audioDeviceReader("SampleRate", app.fs, "SamplesPerFrame", app.frameLen);
                devs = getAudioDevices(tmp); release(tmp);
                if isempty(devs), devs = "Default Microphone"; end
                app.DeviceDropDown.Items = cellstr(devs);
            catch
                try
                    d = audiodevinfo; nm = {d.input.Name}';
                    if isempty(nm), nm = {'Default Microphone'}; end
                    app.DeviceDropDown.Items = nm;
                catch
                    app.DeviceDropDown.Items = {'Default Microphone'};
                end
            end

            % Default mic reader
            app.adr = audioDeviceReader("SampleRate",app.fs,"SamplesPerFrame",app.frameLen, ...
                "Device", app.DeviceDropDown.Value);

            % DSP params
            app.NFFT = 2048;
            app.fAxis = linspace(0, app.fs/2, floor(app.NFFT/2)+1);
            app.win = hann(app.frameLen,'periodic');

            % Buffers
            app.ringBuf = zeros(app.windowSec * app.fs, 1, 'single');
            app.f0Hist = zeros(app.f0MedianWindow,1);
        end

        function loadModel(app)
            try
                here = fileparts(mfilename('fullpath'));
                matPath = fullfile(here, "gender_svm.mat");
                if ~isfile(matPath), matPath = fullfile(fileparts(here), "models", "gender_svm.mat"); end
                if ~isfile(matPath), matPath = "gender_svm.mat"; end

                S = load(matPath, "modelInfo");
                app.cls = S.modelInfo;

                app.afePred = audioFeatureExtractor( ...
                    "SampleRate", app.cls.fs, ...
                    "mfcc", true, ...
                    "mfccDelta", app.cls.useDelta, ...
                    "mfccDeltaDelta", app.cls.useDelta);

                if isprop(app.afePred,'mfccNumCoeffs')
                    try
                        app.afePred.mfccNumCoeffs = app.cls.numMFCC;
                    catch
                    end
                end

                app.useML = true;
                app.StatusLabel.Text = "状态: 模型已加载 (SVM, fs=" + num2str(app.cls.fs) + ...
                    "Hz, nMFCC=" + num2str(app.cls.numMFCC) + ", ΔΔ=" + string(app.cls.useDelta) + ")";
            catch ME
                app.useML = false;
                app.cls = [];
                app.afePred = [];
                app.StatusLabel.Text = "状态: 未找到模型(gender_svm.mat)，可使用基频F0方法 | " + ME.message;
            end
        end

        function onMethodChange(app)
            app.methodChoice = string(app.MethodDropDown.Value);
            app.GenderLabel.Text  = "性别判定: （等待音频播放完毕）";
            app.GenderLabel.FontColor = [0.25 0.25 0.25];
        end
    end

    %% ========== UI Callbacks ==========
    methods (Access = private)
        function onDeviceChange(app, ~, ~)
            if ~isempty(app.adr) && isvalid(app.adr)
                try
                    release(app.adr);
                    app.adr.Device = app.DeviceDropDown.Value;
                catch
                end
            end
        end

        function refreshDevices(app, ~, ~)
            try
                tmp = audioDeviceReader("SampleRate", app.fs, "SamplesPerFrame", app.frameLen);
                devs = getAudioDevices(tmp); release(tmp);
                if isempty(devs), devs = "Default Microphone"; end
                app.DeviceDropDown.Items = cellstr(devs);
                if ~ismember(app.DeviceDropDown.Value, app.DeviceDropDown.Items)
                    app.DeviceDropDown.Value = app.DeviceDropDown.Items{1};
                end
                app.StatusLabel.Text = "状态: 输入设备列表已刷新";
            catch ME
                app.StatusLabel.Text = "错误: 无法获取输入设备 - " + ME.message;
            end
        end

        function onBrowseFile(app, ~, ~)
            [f,p] = uigetfile({'*.wav;*.flac;*.mp3','Audio Files'; '*.*','All Files'}, '选择音频文件');
            if isequal(f,0), return; end
            app.FileEditField.Value = fullfile(p,f);
            app.useFile = true;
            app.StatusLabel.Text = "状态: 已选择文件, 点击 播放文件 或 开始采集";
            app.GenderLabel.Text  = "性别判定: （等待音频播放完毕）";
            app.GenderLabel.FontColor = [0.25 0.25 0.25];
        end

        function onPlayFile(app, ~, ~)
            if isempty(app.FileEditField.Value)
                app.StatusLabel.Text = "请先选择音频文件";
                return;
            end
            app.startAcq();
        end

        function onTestBeep(app, ~, ~)
            fsb = 16000; t = (0:fsb-1)'/fsb; beep = 0.2*sin(2*pi*1000*t);
            try
                p = audioplayer(beep, fsb);
                playblocking(p);
                app.StatusLabel.Text = "状态: 测试铃声已播放";
            catch ME
                app.StatusLabel.Text = "错误: 铃声播放失败 - " + ME.message;
            end
        end

        function startAcq(app, ~, ~)
            try
                app.StartButton.Enable = 'off';
                app.FilePlayButton.Enable = 'off';
                app.FileBrowseButton.Enable = 'off';

                if ~isempty(app.timerObj) && isvalid(app.timerObj)
                    stop(app.timerObj); delete(app.timerObj);
                end

                app.useFile = ~isempty(app.FileEditField.Value);

                if app.useFile
                    % Memory pre-read + audioplayer playback
                    fp = app.FileEditField.Value;
                    [x,fs] = audioread(fp);
                    app.fileData = x(:,1);
                    app.fileFs = fs;
                    app.fileIdx = 1;

                    if ~isempty(app.filePlayer)
                        try, stop(app.filePlayer); catch, end
                    end
                    app.filePlayer = audioplayer(app.fileData, app.fileFs);

                    % playback-finished callback -> final decision
                    app.filePlayer.StopFcn = @(src,evt) app.onPlaybackFinished();

                    play(app.filePlayer);

                    app.prepareProcessing(app.fileFs);
                    app.StatusLabel.Text = "状态: 文件模式(内存预读) | 播放中... 播放完将给出性别判定";
                else
                    % Mic mode
                    if isempty(app.adr) || ~isvalid(app.adr), app.initAudio(); end
                    devIn = app.DeviceDropDown.Value;
                    if app.adr.Device ~= devIn
                        release(app.adr); app.adr.Device = devIn;
                    end
                    app.prepareProcessing(app.fs);
                    app.StatusLabel.Text = "状态: 麦克风模式 | 结束后可按停止做一次判定（使用最近缓冲区）";
                end

                % Timer
                prdFs = app.fs; if app.useFile, prdFs = app.fileFs; end
                per = max(app.tickFrames * app.frameLen / prdFs, 0.01);
                app.timerObj = timer( ...
                    'ExecutionMode','fixedSpacing', ...
                    'BusyMode','queue', ...
                    'Period', per, ...
                    'TimerFcn', @(~,~)app.updateLoopSafe());
                start(app.timerObj);
            catch ME
                app.StatusLabel.Text = "错误: " + ME.message;
                app.StartButton.Enable = 'on';
                app.FilePlayButton.Enable = 'on';
                app.FileBrowseButton.Enable = 'on';
            end
        end

        function stopAcq(app, ~, ~)
            % Stop capture/playback
            if ~isempty(app.timerObj) && isvalid(app.timerObj)
                stop(app.timerObj); delete(app.timerObj);
            end
            if ~isempty(app.adr) && isvalid(app.adr), release(app.adr); end
            if ~isempty(app.filePlayer)
                try, stop(app.filePlayer); catch, end
            end

            % Do one final decision
            try
                if app.useFile && ~isempty(app.fileData)
                    app.finalDecisionOnData(app.fileData, app.fileFs);
                else
                    ybuf = app.getRollingData();
                    if ~isempty(ybuf)
                        app.finalDecisionOnData(ybuf, app.fs);
                    end
                end
            catch ME
                app.StatusLabel.Text = "错误: 停止时判定失败 - " + ME.message;
            end

            app.StartButton.Enable = 'on';
            app.FilePlayButton.Enable = 'on';
            app.FileBrowseButton.Enable = 'on';
            app.StatusLabel.Text = "状态: 已停止";
        end

        function onPlaybackFinished(app)
            % Final decision after file finished
            try
                if ~isempty(app.fileData)
                    app.finalDecisionOnData(app.fileData, app.fileFs);
                end
            catch ME
                app.StatusLabel.Text = "错误: 播放结束判定失败 - " + ME.message;
            end
        end

        function prepareProcessing(app, fsNew)
            app.fs = fsNew;
            app.fAxis = linspace(0, app.fs/2, floor(app.NFFT/2)+1);
            app.win = hann(app.frameLen,'periodic');
            app.ringBuf = zeros(app.windowSec*app.fs,1,'single');
            app.ringPtr = 1;
            app.f0Hist(:) = 0; app.f0HistPtr = 1; app.f0HistFilled = false;

            app.t0 = tic;
            app.lastPlotT = 0;
            app.lastSpecT = 0;

            app.GenderLabel.Text  = "性别判定: （等待音频播放完毕）";
            app.GenderLabel.FontColor = [0.25 0.25 0.25];
        end
    end

    %% ========== Timer callbacks ==========
    methods (Access = private)
        function updateLoopSafe(app)
            try
                app.updateLoopCore();
            catch ME
                try, app.stopAcq(); end
                app.StatusLabel.Text = "错误: " + ME.message;
            end
        end

        function updateLoopCore(app)
            prdFs = app.fs; if app.useFile, prdFs = app.fileFs; end
            lastFrame = [];

            % base index from audioplayer clock if available
            if app.useFile && ~isempty(app.filePlayer)
                try
                    base = get(app.filePlayer,'CurrentSample'); % 1-based
                    if base <= 0, base = app.fileIdx; end
                catch
                    base = app.fileIdx;
                end
            else
                base = app.fileIdx;
            end

            for k = 1:app.tickFrames
                if app.useFile
                    i1 = base + (k-1)*app.frameLen;
                    i2 = i1 + app.frameLen - 1;
                    if i1 > numel(app.fileData)
                        return; % StopFcn will trigger
                    end
                    i2 = min(i2, numel(app.fileData));
                    x = app.fileData(i1:i2);
                    if numel(x) < app.frameLen, x(end+1:app.frameLen,1) = 0; end
                else
                    if isempty(app.adr) || ~isvalid(app.adr), return; end
                    x = app.adr(); if isempty(x), return; end
                    x = x(:,1);
                end

                % Update rolling buffer
                n = numel(x);
                idx = app.ringPtr : min(app.ringPtr+n-1, numel(app.ringBuf));
                app.ringBuf(idx) = x(1:numel(idx));
                left = n - numel(idx);
                if left > 0, app.ringBuf(1:left) = x(end-left+1:end); end
                app.ringPtr = mod(app.ringPtr + n - 1, numel(app.ringBuf)) + 1;

                lastFrame = x;
            end

            % For fallback path (no player), advance local index
            if app.useFile && (isempty(app.filePlayer) || ~isplaying(app.filePlayer))
                app.fileIdx = app.fileIdx + app.tickFrames*app.frameLen;
            end

            % Plotting (no real-time gender decision)
            nowT = toc(app.t0);
            if nowT - app.lastPlotT >= 1/app.targetFPS
                t = (0:numel(app.ringBuf)-1)/prdFs;
                plot(app.UIAxesTime, t, app.ringBuf);
                app.UIAxesTime.XLim = [max(0,t(end)-app.windowSec) t(end)];

                X = fft(double(lastFrame).*double(app.win), app.NFFT);
                mag = abs(X(1:numel(app.fAxis))); mag = mag / max(1e-12, max(mag));
                plot(app.UIAxesFreq, app.fAxis, 20*log10(mag+1e-12));
                app.UIAxesFreq.XLim = [0 prdFs/2]; app.UIAxesFreq.YLim = [-80 0];
                app.lastPlotT = nowT;
            end

            if nowT - app.lastSpecT >= 1/app.targetSpecFPS
                y = double(app.getRollingData());
                if numel(y) >= 512
                    [S,F,Tspec] = spectrogram(y, 256, 128, 512, prdFs, "yaxis");
                    imagesc(app.UIAxesSpec, Tspec, F, 20*log10(abs(S)+1e-6));
                    axis(app.UIAxesSpec,'xy');
                    app.UIAxesSpec.YLim = [0 min(4000, prdFs/2)];
                end
                app.lastSpecT = nowT;
            end

            % Display F0 on ~120 ms recent audio (avoid too-short frame issue)
            f0_disp = 0;
            try
                y4f0 = app.getRecentSegment( round(0.12 * prdFs) ); % 约 120 ms
                [f0v, mask] = app.getF0Track(y4f0, prdFs);
                if any(mask)
                    % 取最近的一个有效 F0
                    f0_disp = f0v(find(mask,1,'last'));
                end
            catch
            end
            app.updateF0HistoryAndLabel(f0_disp);

            drawnow limitrate
        end

        function finalDecisionOnData(app, x, fs)
            % Unified entry: do one final decision on whole audio
            if size(x,2) > 1, x = mean(x,2); end

            method = string(app.methodChoice);
            if method == "机器学习"
                if ~app.useML || isempty(app.cls) || isempty(app.afePred)
                    app.StatusLabel.Text = "状态: 模型未就绪，已自动改用基频法";
                    app.finalDecisionF0(x, fs);
                else
                    app.finalDecisionML(x, fs);
                end
            else
                app.finalDecisionF0(x, fs);
            end
        end

        function finalDecisionF0(app, x, fs)
            % Whole-file F0 median with unified logic and threshold
            try
                [f0, mask] = app.getF0Track(x, fs);
                v = f0(mask);
                if isempty(v)
                    app.GenderLabel.Text = "性别判定: 静音/无有效基频（F0）";
                    app.GenderLabel.FontColor = [0.25 0.25 0.25];
                    return;
                end
                f0med = median(v);
                thr = app.ThresholdEditField.Value;
                if f0med >= thr
                    app.GenderLabel.Text = sprintf("性别判定: 女声（F0） | F0中位数=%.1f Hz, 阈值=%.1f Hz", f0med, thr);
                    app.GenderLabel.FontColor = [0.85 0.2 0.2];
                else
                    app.GenderLabel.Text = sprintf("性别判定: 男声（F0） | F0中位数=%.1f Hz, 阈值=%.1f Hz", f0med, thr);
                    app.GenderLabel.FontColor = [0.2 0.4 0.9];
                end
            catch ME
                app.GenderLabel.Text = "性别判定: F0 计算失败";
                app.StatusLabel.Text = "错误: " + ME.message;
            end
        end

        function finalDecisionML(app, x, fs)
            % Whole-file: sliding windows -> features -> P(male) -> EMA smoothing
            % Decision: "多数投票" / "均值" / "双指标"; with F0 guard near boundary
            try
                if isempty(x)
                    app.GenderLabel.Text = "性别判定: 输入为空";
                    app.GenderLabel.FontColor = [0.25 0.25 0.25];
                    return;
                end

                % resample to model fs
                if fs ~= app.cls.fs
                    x = resample(x, app.cls.fs, fs);
                end
                fs = app.cls.fs;

                % seg + hop consistent with training
                sec  = app.cls.segSec;   if isempty(sec) || sec<=0, sec = 2.5; end
                Nseg = round(sec * fs);

                hopSec = 1.25;
                if isfield(app.cls,'hopAugSec') && app.cls.hopAugSec > 0
                    hopSec = app.cls.hopAugSec;
                end
                Nh = max(1, round(hopSec * fs));

                if numel(x) < Nseg
                    x = repmat(x, ceil(Nseg/numel(x)), 1);
                end
                starts = 1:Nh:max(1, numel(x) - Nseg + 1);
                if isempty(starts), starts = 1; end

                pMale = zeros(numel(starts), 1, 'single');

                for ii = 1:numel(starts)
                    s = starts(ii); e = s + Nseg - 1;
                    if e > numel(x), xb = x(end-Nseg+1:end); else, xb = x(s:e); end

                    % features
                    F = extract(app.afePred, xb);
                    f = app.aggregateStats(F);

                    if isfield(app.cls,'usePitchStats') && app.cls.usePitchStats
                        p10 = app.computePitchStats(xb, fs);
                        f   = single([f, p10]);
                    end

                    % pad/trunc
                    tgt = app.cls.featDimAgg;
                    if size(f,2) < tgt
                        f(:, end+1:tgt) = 0;
                    elseif size(f,2) > tgt
                        f = f(:,1:tgt);
                    end

                    % strong check
                    if size(f,2) ~= numel(app.cls.mu)
                        error("特征维不一致：f=%d, mu=%d", size(f,2), numel(app.cls.mu));
                    end

                    % standardize
                    z = (f - app.cls.mu) ./ max(app.cls.sig, 1e-12);

                    % probability (respect ClassNames order)
                    [~, P] = predict(app.cls.svmMdl, z);
                    clsNames = string(app.cls.svmMdl.ClassNames);
                    colMale  = find(clsNames == "male", 1);
                    if isempty(colMale)
                        error("模型 ClassNames 里找不到 'male'。ClassNames=%s", strjoin(clsNames,", "));
                    end
                    pMale(ii) = P(:, colMale);
                end

                % EMA smoothing
                alpha = 0.6;
                if isfield(app.cls, 'smoothAlpha'), alpha = app.cls.smoothAlpha; end
                p_s = filter(alpha, [1 -(1-alpha)], pMale, pMale(1)*(1-alpha));

                % metrics
                thr    = app.mlThr;
                pMean  = mean(p_s);
                ratioM = mean(p_s >= thr);
                nM     = nnz(p_s >= thr);  N = numel(p_s);

                % F0 guard (whole-file)
                [f0_all, msk] = app.getF0Track(x, fs);
                vv = f0_all(msk);
                if isempty(vv), f0med = 0; else, f0med = median(vv); end

                strat = string(app.mlStrategy);
                isMale = false;
                switch strat
                    case "均值"
                        isMale = (pMean >= thr);
                    case "多数投票"
                        isMale = (nM >= (N - nM));
                    case "双指标"
                        isMale = (pMean >= app.mlFemaleBias) || (nM >= (N - nM));
                    otherwise
                        isMale = (pMean >= thr);
                end

                % near-boundary guard with F0
                if isMale && abs(pMean - 0.5) <= app.f0GuardBand && f0med >= app.f0GuardHz
                    isMale = false;
                end

                if isMale
                    app.GenderLabel.Text = sprintf("性别判定: 男声（ML/%s） | μ=%.2f, maleRatio=%.2f (%d/%d), F0med=%.1fHz", ...
                        char(strat), pMean, ratioM, nM, N, f0med);
                    app.GenderLabel.FontColor = [0.2 0.4 0.9];
                else
                    app.GenderLabel.Text = sprintf("性别判定: 女声（ML/%s） | μ=%.2f, maleRatio=%.2f (%d/%d), F0med=%.1fHz", ...
                        char(strat), pMean, ratioM, nM, N, f0med);
                    app.GenderLabel.FontColor = [0.85 0.2 0.2];
                end

            catch ME
                app.GenderLabel.Text  = "性别判定: ML 计算失败";
                app.StatusLabel.Text  = "错误: " + ME.message;
            end
        end

        function [f0, mask] = getF0Track(app, x, fs)
            % Unified F0 extractor used everywhere in the app

            % 1) Relative-energy gating (frame RMS vs whole-signal RMS)
            r = sqrt(mean(x.^2) + eps);
            xGate = x;
            if r > 0
                frm = round(app.f0WinSec*fs);
                hop = round(app.f0HopSec*fs);
                if numel(x) >= frm
                    w = hann(frm,"periodic");
                    nFrm = floor((numel(x)-frm)/hop)+1;
                    keep = false(nFrm,1);
                    for i = 1:nFrm
                        idx = (i-1)*hop + (1:frm);
                        e = sqrt(mean((x(idx).*w).^2) + eps);
                        if 20*log10(e/(r+eps)) >= app.f0MinVoicedRMSdB
                            keep(i) = true;
                        end
                    end
                    if any(keep)
                        xGate = [];
                        for i = 1:nFrm
                            if keep(i)
                                idx = (i-1)*hop + (1:frm);
                                xGate = [xGate; x(idx)]; %#ok<AGROW>
                            end
                        end
                    end
                end
            end

            % 2) Pitch with unified params
            WL = round(app.f0WinSec*fs);
            OL = max(0, WL - round(app.f0HopSec*fs));
            try
                [f0, ~] = pitch(xGate, fs, ...
                    "WindowLength", WL, ...
                    "OverlapLength", OL, ...
                    "Range", app.f0Range, ...
                    "Method","CEP");
            catch
                f0 = zeros(0,1);
            end
            mask = (f0 > 0);

            % 3) Robustify on log-F0 with median filter (or movmedian fallback)
            if any(mask)
                lf0 = log(f0(mask));
                k   = max(3, round(0.050/ app.f0HopSec));   % ~50 ms median window
                try
                    lf0 = medfilt1(lf0, k, "truncate");
                catch
                    lf0 = movmedian(lf0, k, "Endpoints","shrink");
                end
                f0(mask) = exp(lf0);
            end
        end

        function f0med = updateF0HistoryAndLabel(app, f0)
            if app.f0HistPtr > numel(app.f0Hist), app.f0HistPtr = 1; app.f0HistFilled = true; end
            app.f0Hist(app.f0HistPtr) = f0; app.f0HistPtr = app.f0HistPtr + 1;

            if app.f0HistFilled
                vals = app.f0Hist(app.f0Hist>0);
            else
                k = max(app.f0HistPtr-2,1);
                vals = app.f0Hist(1:k); vals = vals(vals>0);
            end
            if isempty(vals), f0med = 0; else, f0med = median(vals); end
            app.F0Label.Text = sprintf("F0 当前: %.1f Hz | 平滑: %.1f Hz", f0, f0med);
        end

        function y = getRollingData(app)
            N = numel(app.ringBuf); p = app.ringPtr;
            y = [app.ringBuf(p:end); app.ringBuf(1:p-1)];
        end

        function y = getRecentSegment(app, needN)
            yall = app.getRollingData();
            if numel(yall) < needN
                rep = ceil(needN/numel(yall));
                y = repmat(yall, rep, 1);
            else
                y = yall(end-needN+1:end);
            end
        end

        function f = aggregateStats(app, F)
            mu  = mean(F,1);  sd = std(F,[],1);
            md  = median(F,1);
            q25 = app.qtile(F,0.25);  q75 = app.qtile(F,0.75);
            f = single([mu, sd, md, q25, q75]);    % 1 x (5*featDim)
        end

        function q = qtile(~, F, p)
            try
                q = quantile(F, p, 1);
            catch
                q = prctile(F, p*100, 1);
            end
        end
    end

    %% ========== Entry points ==========
    methods (Access = public)
        function app = RealTimeVoiceApp()
            createUI(app);
            initAudio(app);
            loadModel(app);  % try SVM model; else F0
            app.UIFigure.CloseRequestFcn = @(~,~) onClose(app);
        end

        function onClose(app)
            stopAcq(app);
            delete(app.UIFigure);
        end
    end
end


