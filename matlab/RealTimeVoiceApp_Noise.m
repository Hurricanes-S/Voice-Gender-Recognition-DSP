classdef RealTimeVoiceApp_Noise < handle
    % 纯 figure+uicontrol 实时语音 + 加噪/去噪 + 性别判定演示
    % - 视图模式(滚动/进度)：播放到第几秒，波形/谱图就显示到第几秒
    % - 播放结束强制刷新尾段
    % - 包含智能去噪：风扇/键盘/雨声专用 + 通用多法
    

    %% =============== 公共 UI ===============
    properties (Access = public)
        UIFigure
        StartButton, StopButton
        DeviceDropDownLabel, DeviceDropDown, RefreshButton
        NameLabel, IDLabel, DateLabel, StatusLabel
        F0Label, GenderLabel
        ThresholdEditFieldLabel, ThresholdEditField
        FileEditField, FileBrowseButton, FilePlayButton
        OutputInfoLabel, TestBeepButton
        MethodDropDownLabel, MethodDropDown
        NoiseTypeLabel, NoiseTypeDropDown
        SNRLabel, SNRField, AddNoiseButton
        DenoiseMethodLabel, DenoiseDropDown
        DenoiseGainLabel, DenoiseGainField, DenoiseButton
        PlayNoisyButton, PlayDenoisedButton, RestorePlotButton
        SNRCompareLabel
        ViewModeLabel, ViewModeDropDown  % 视图模式选择
        PlotPanel, PlotTiles
        UIAxesTime, UIAxesFreq, UIAxesSpec
    end

    %% =============== 内部状态 ===============
    properties (Access = private)
        adr
        fs = 16000
        frameLen = 1024
        hopLen   = 512
        NFFT     = 2048
        win
        fAxis
        windowSec = 5
        ringBuf
        ringPtr = 1
        timerObj
        targetFPS = 30
        targetSpecFPS = 10
        lastPlotT = 0
        lastSpecT = 0
        lastFreqT = 0
        validCount = 0;
        t0

        % 文件/数组播放
        useFile logical = false
        fileData double = []
        fileFs   double = 16000
        filePlayer
        fileIdx = 1
        tickFrames = 2

        % 视图模式
        viewMode string = "滚动"   % "滚动" / "进度"

        % F0/ML
        f0WinSec = 0.040; f0HopSec = 0.010; f0Range  = [60 340];
        f0MinVoicedRMSdB = -35; f0Hist; f0HistPtr = 1; f0HistFilled = false;
        cls, afePred, useML logical = false
        methodChoice string = "机器学习"; mlStrategy string = "双指标";
        mlThr double = 0.50; mlFemaleBias double = 0.80; f0GuardBand double = 0.05; f0GuardHz double = 180;

        % 噪声/去噪
        noiseType string = "风扇声"; noiseSNRdB double = 0; denoiseMethod string = "智能(按噪声)";
        denoiseGainDB double = 12; lastClean double = []; lastNoisy double = []; lastDenoised double = [];

        compareMode logical = false
        currentMode string = "实时"
    end

    %% =============== 构造/析构 ===============
    methods (Access = public)
        function app = RealTimeVoiceApp_Noise()
            app.createUI();
            app.initAudio();
            app.loadModel();
            set(app.UIFigure,'CloseRequestFcn',@(s,e)app.onClose());
        end

        function onClose(app)
            app.compareMode = true;
            app.safeStopTimersAndAudio();
            try, release(app.adr); catch, end
            if ~isempty(app.UIFigure) && isgraphics(app.UIFigure), delete(app.UIFigure); end
        end
    end

    %% =============== 私有方法 ===============
    methods (Access = private)

        %% ---------- UI ----------
        function createUI(app)
            app.UIFigure = figure('Name','Copy\_of\_RealTimeVoiceApp\_Noise',...
                'Position',[90 80 1220 780],'MenuBar','none','NumberTitle','off','Color',[1 1 1]);

            app.NameLabel = uicontrol(app.UIFigure,'Style','text','String','姓名: 示例用户','FontWeight','bold',...
                'HorizontalAlignment','left','BackgroundColor',[1 1 1],'Position',[20 742 200 22]);
            app.IDLabel   = uicontrol(app.UIFigure,'Style','text','String','学号: 20250000','FontWeight','bold',...
                'HorizontalAlignment','left','BackgroundColor',[1 1 1],'Position',[230 742 220 22]);
            app.DateLabel = uicontrol(app.UIFigure,'Style','text','String',['日期: ' datestr(date,'yyyy-mm-dd')],'FontWeight','bold',...
                'HorizontalAlignment','left','BackgroundColor',[1 1 1],'Position',[460 742 220 22]);

            app.DeviceDropDownLabel = uicontrol(app.UIFigure,'Style','text','String','输入设备:',...
                'HorizontalAlignment','left','BackgroundColor',[1 1 1],'Position',[20 706 70 22]);
            app.DeviceDropDown = uicontrol(app.UIFigure,'Style','popupmenu','String',{'加载中...'},...
                'Position',[95 706 220 22],'Callback',@(s,e)app.onDeviceChange());
            app.RefreshButton  = uicontrol(app.UIFigure,'Style','pushbutton','String','刷新输入',...
                'Position',[325 702 90 28],'Callback',@app.refreshDevices);
            app.StatusLabel    = uicontrol(app.UIFigure,'Style','text','String','状态: 就绪',...
                'HorizontalAlignment','left','BackgroundColor',[1 1 1],'ForegroundColor',[0.2 0.5 0.2],...
                'Position',[430 706 760 22]);

            app.StartButton = uicontrol(app.UIFigure,'Style','pushbutton','String','开始采集/播放',...
                'Position',[20 666 120 28],'Callback',@app.startAcq);
            app.StopButton  = uicontrol(app.UIFigure,'Style','pushbutton','String','停止',...
                'Position',[150 666 80 28],'Callback',@app.stopAcq);

            app.ThresholdEditFieldLabel = uicontrol(app.UIFigure,'Style','text','String','基频法阈值F0(Hz):',...
                'HorizontalAlignment','left','BackgroundColor',[1 1 1],'Position',[240 668 120 22]);
            app.ThresholdEditField = uicontrol(app.UIFigure,'Style','edit','String','165','Position',[360 666 80 24]);

            app.MethodDropDownLabel = uicontrol(app.UIFigure,'Style','text','String','判定方法:',...
                'HorizontalAlignment','left','BackgroundColor',[1 1 1],'Position',[450 668 70 22]);
            app.MethodDropDown = uicontrol(app.UIFigure,'Style','popupmenu','String',{'机器学习','基频F0'},'Value',1,...
                'Position',[520 666 120 22],'Callback',@(s,e)app.onMethodChange());

            app.TestBeepButton = uicontrol(app.UIFigure,'Style','pushbutton','String','测试铃声',...
                'Position',[650 664 90 28],'Callback',@app.onTestBeep);

            app.F0Label = uicontrol(app.UIFigure,'Style','text','String','F0 当前: -- | 平滑: --',...
                'HorizontalAlignment','left','BackgroundColor',[1 1 1],'FontWeight','bold','Position',[750 668 220 22]);
            app.GenderLabel = uicontrol(app.UIFigure,'Style','text','String','性别判定: （等待音频播放完毕）',...
                'HorizontalAlignment','left','BackgroundColor',[1 1 1],'FontWeight','bold','Position',[980 668 300 22]);

            app.FileEditField = uicontrol(app.UIFigure,'Style','edit','String','',...
                'Enable','inactive','HorizontalAlignment','left','Position',[20 632 380 24]);
            app.FileBrowseButton = uicontrol(app.UIFigure,'Style','pushbutton','String','选择音频',...
                'Position',[410 630 90 28],'Callback',@app.onBrowseFile);
            app.FilePlayButton   = uicontrol(app.UIFigure,'Style','pushbutton','String','播放文件',...
                'Position',[510 630 90 28],'Callback',@app.onPlayFile);
            app.OutputInfoLabel  = uicontrol(app.UIFigure,'Style','text','String','输出设备: 系统默认(audioplayer)',...
                'HorizontalAlignment','left','BackgroundColor',[1 1 1],'Position',[620 632 260 22]);

            app.NoiseTypeLabel = uicontrol(app.UIFigure,'Style','text','String','噪声类型:',...
                'HorizontalAlignment','left','BackgroundColor',[1 1 1],'Position',[20 598 70 22]);
            app.NoiseTypeDropDown = uicontrol(app.UIFigure,'Style','popupmenu','String',{'风扇声','键盘声','雨声','白噪声'},'Value',1,...
                'Position',[90 598 100 22],'Callback',@(s,e)app.setNoiseType(string(s.String{s.Value})));

            app.SNRLabel = uicontrol(app.UIFigure,'Style','text','String','目标SNR(dB):',...
                'HorizontalAlignment','left','BackgroundColor',[1 1 1],'Position',[200 598 90 22]);
            app.SNRField = uicontrol(app.UIFigure,'Style','edit','String','0','Position',[290 596 60 24],...
                'Callback',@(s,e)app.setNoiseSNR(str2double(get(s,'String'))));

            app.AddNoiseButton = uicontrol(app.UIFigure,'Style','pushbutton','String','添加噪声',...
                'Position',[360 594 90 28],'Callback',@(~,~)app.onAddNoise());

            app.DenoiseMethodLabel = uicontrol(app.UIFigure,'Style','text','String','去噪方法:',...
                'HorizontalAlignment','left','BackgroundColor',[1 1 1],'Position',[460 598 70 22]);
            app.DenoiseDropDown = uicontrol(app.UIFigure,'Style','popupmenu', ...
                'String',{'智能(按噪声)','谱减法','软门限谱门控','维纳(DD)','Log-MMSE','Wavelet','Wiener+MS'}, ...
                'Value',1,'Position',[530 598 120 22],...
                'Callback',@(s,e)app.setDenoiseMethod(string(s.String{s.Value})));

            app.DenoiseGainLabel = uicontrol(app.UIFigure,'Style','text','String','去噪增益(dB):',...
                'HorizontalAlignment','left','BackgroundColor',[1 1 1],'Position',[660 598 90 22]);
            app.DenoiseGainField = uicontrol(app.UIFigure,'Style','edit','String','12',...
                'Position',[750 596 50 24],'Callback',@(s,e)app.setDenoiseGain(str2double(get(s,'String'))));

            app.DenoiseButton = uicontrol(app.UIFigure,'Style','pushbutton','String','执行去噪',...
                'Position',[810 594 80 28],'Callback',@(~,~)app.onDenoise());
            app.PlayNoisyButton = uicontrol(app.UIFigure,'Style','pushbutton','String','播放加噪',...
                'Position',[900 594 80 28],'Callback',@(~,~)app.onPlayNoisy());
            app.PlayDenoisedButton = uicontrol(app.UIFigure,'Style','pushbutton','String','播放去噪',...
                'Position',[990 594 80 28],'Callback',@(~,~)app.onPlayDenoised());
            app.RestorePlotButton = uicontrol(app.UIFigure,'Style','pushbutton','String','恢复实时显示',...
                'Position',[1080 594 100 28],'Callback',@(~,~)app.restoreRealtime());

            app.SNRCompareLabel = uicontrol(app.UIFigure,'Style','text','String','SNR: -- dB → -- dB',...
                'HorizontalAlignment','left','BackgroundColor',[1 1 1],'FontWeight','bold','Position',[20 568 300 22]);

            % 视图模式
            app.ViewModeLabel = uicontrol(app.UIFigure,'Style','text','String','显示方式:',...
                'HorizontalAlignment','left','BackgroundColor',[1 1 1],'Position',[330 568 60 22]);
            app.ViewModeDropDown = uicontrol(app.UIFigure,'Style','popupmenu','String',{'滚动(最近5秒)','进度(从0秒到当前)'},'Value',1,...
                'Position',[395 568 160 22],'Callback',@(s,e)app.onViewModeChange(s));

            % 绘图区
            app.PlotPanel = uipanel('Parent',app.UIFigure,'Units','normalized','Position',[0.02 0.06 0.96 0.58],...
                'BorderType','none','BackgroundColor',[1 1 1]);
            app.PlotTiles = tiledlayout(app.PlotPanel,3,1,'TileSpacing','loose','Padding','compact');

            app.UIAxesTime = nexttile(app.PlotTiles,1);
            app.safeTitle(app.UIAxesTime,'时域波形'); app.safeXLabel(app.UIAxesTime,'时间 (s)'); app.safeYLabel(app.UIAxesTime,'幅值'); grid(app.UIAxesTime,'on');

            app.UIAxesFreq = nexttile(app.PlotTiles,2);
            app.safeTitle(app.UIAxesFreq,'幅度谱'); app.safeXLabel(app.UIAxesFreq,'频率 (Hz)'); app.safeYLabel(app.UIAxesFreq,'幅度 (dB)'); grid(app.UIAxesFreq,'on');

            app.UIAxesSpec = nexttile(app.PlotTiles,3);
            app.safeTitle(app.UIAxesSpec,'时频图(谱图, dB)'); app.safeXLabel(app.UIAxesSpec,'时间 (s)'); app.safeYLabel(app.UIAxesSpec,'频率 (Hz)');

            app.killAxesInteractions(app.UIAxesTime);
            app.killAxesInteractions(app.UIAxesFreq);
            app.killAxesInteractions(app.UIAxesSpec);
        end

        %% ---------- 音频/模型 ----------
        function initAudio(app)
            try
                tmp = audioDeviceReader("SampleRate", app.fs, "SamplesPerFrame", app.frameLen);
                devs = getAudioDevices(tmp); release(tmp);
                if isempty(devs), devs = "Default Microphone"; end
                set(app.DeviceDropDown,'String',cellstr(devs),'Value',1);
            catch
                set(app.DeviceDropDown,'String',{'Default Microphone'},'Value',1);
            end
            devName = app.getSelectedDevice();
            app.adr = audioDeviceReader("SampleRate",app.fs,"SamplesPerFrame",app.frameLen,"Device",devName);
            app.NFFT = 2048; app.fAxis = linspace(0,app.fs/2,floor(app.NFFT/2)+1);
            app.win = hann(app.frameLen,'periodic');
            app.ringBuf = zeros(app.windowSec*app.fs,1,'single');
            app.f0Hist  = zeros(15,1);
        end

        function loadModel(app)
            try
                here = fileparts(mfilename('fullpath'));
                p = fullfile(here,"gender_svm.mat");
                if ~isfile(p), p = fullfile(fileparts(here), "models", "gender_svm.mat"); end
                if ~isfile(p), p = "gender_svm.mat"; end
                S = load(p,"modelInfo");
                app.cls = S.modelInfo;
                app.afePred = audioFeatureExtractor("SampleRate",app.cls.fs,"mfcc",true,...
                    "mfccDelta",app.cls.useDelta,"mfccDeltaDelta",app.cls.useDelta);
                if isprop(app.afePred,'mfccNumCoeffs'), try, app.afePred.mfccNumCoeffs = app.cls.numMFCC; catch, end, end
                set(app.StatusLabel,'String',sprintf('状态: 模型已加载(SVM fs=%d, MFCC=%d,ΔΔ=%d)',app.cls.fs,app.cls.numMFCC,app.cls.useDelta));
                app.useML = true;
            catch
                app.useML = false; set(app.StatusLabel,'String','状态: 未找到模型，使用基频法');
            end
        end

        %% ---------- 设备/文件 ----------
        function onDeviceChange(app, varargin)
            if ~isempty(app.adr)
                try, release(app.adr); app.adr.Device = app.getSelectedDevice(); catch, end
            end
        end
        function refreshDevices(app, varargin)
            try
                tmp = audioDeviceReader("SampleRate", app.fs, "SamplesPerFrame", app.frameLen);
                devs = getAudioDevices(tmp); release(tmp);
                if isempty(devs), devs = "Default Microphone"; end
                set(app.DeviceDropDown,'String',cellstr(devs),'Value',1);
                set(app.StatusLabel,'String','状态: 输入设备列表已刷新');
            catch ME
                set(app.StatusLabel,'String',['错误: ' ME.message]);
            end
        end

        function onBrowseFile(app, varargin)
            [f,p] = uigetfile({'*.wav;*.flac;*.mp3','Audio Files'; '*.*','All Files'},'选择音频文件');
            if isequal(f,0), return; end
            set(app.FileEditField,'String',fullfile(p,f));
            set(app.StatusLabel,'String','状态: 已选择文件, 点击\"播放文件\"或\"开始采集\"');
            set(app.GenderLabel,'String','性别判定: （等待音频播放完毕）','ForegroundColor',[0.25 0.25 0.25]);
            try
                [x,fs] = audioread(get(app.FileEditField,'String'));
                x = x(:,1); if fs~=app.fs, x = resample(x,app.fs,fs); fs=app.fs; end
                x = x / max(1e-9,max(abs(x))); app.lastClean = x(:);
            catch, end
        end

        function onPlayFile(app, varargin)
            if isempty(get(app.FileEditField,'String'))
                set(app.StatusLabel,'String','请先选择音频文件'); return;
            end
            try
                [x,fs] = audioread(get(app.FileEditField,'String')); x = x(:,1);
                % 关键：统一到 app.fs 再播放，避免后续与加噪/去噪采样率不一致
                if fs ~= app.fs
                    x  = resample(x, app.fs, fs);
                    fs = app.fs;
                end
                app.playArray(x, fs, "原始");   % 这里的 fs 此时等于 app.fs
            catch ME
                set(app.StatusLabel,'String',['错误: 播放文件失败 - ' ME.message]);
            end
        end

        %% ---------- 开始/停止 ----------
        function startAcq(app, varargin)
            try
                app.compareMode = false;
                app.safeStopTimersAndAudio();
                set(app.StartButton,'Enable','off'); set(app.FilePlayButton,'Enable','off'); set(app.FileBrowseButton,'Enable','off');

                if ~isempty(get(app.FileEditField,'String')) && ~app.useFile
                    [x,fs] = audioread(get(app.FileEditField,'String'));
                    app.playArray(x(:,1), fs, "原始");
                    return;
                end

                app.useFile = false; app.currentMode = "实时";
                if isempty(app.adr), app.initAudio(); end
                try, release(app.adr); catch, end
                app.adr.Device = app.getSelectedDevice();
                app.prepareProcessing(app.fs);
                set(app.StatusLabel,'String','状态: 麦克风模式 | 结束后按\"停止\"判定（最近缓冲）');

                prdFs = app.fs; per = max(app.tickFrames*app.frameLen/prdFs, 0.01);
                app.timerObj = timer('ExecutionMode','fixedSpacing','BusyMode','queue','Period',per,...
                    'TimerFcn',@(~,~)app.updateLoopSafe());
                start(app.timerObj);
            catch ME
                set(app.StatusLabel,'String',['错误: ' ME.message]);
                set(app.StartButton,'Enable','on'); set(app.FilePlayButton,'Enable','on'); set(app.FileBrowseButton,'Enable','on');
            end
        end

        function stopAcq(app, varargin)
            app.safeStopTimersAndAudio();
            try
                if app.useFile && ~isempty(app.fileData)
                    app.finalDecisionOnData(app.fileData, app.fileFs); app.lastClean = app.fileData(:);
                else
                    ybuf = app.getRollingData(); if ~isempty(ybuf), app.finalDecisionOnData(ybuf, app.fs); app.lastClean = ybuf(:); end
                end
            catch ME
                set(app.StatusLabel,'String',['错误: 停止时判定失败 - ' ME.message]);
            end
            set(app.StartButton,'Enable','on'); set(app.FilePlayButton,'Enable','on'); set(app.FileBrowseButton,'Enable','on');
            set(app.StatusLabel,'String','状态: 已停止');
        end

        function playArray(app, x, fs, mode)
            x = x(:);
            app.compareMode = false;
            app.currentMode = string(mode);
            app.safeStopTimersAndAudio();

            app.fileData = x;
            app.fileFs   = fs;
            app.useFile  = true;
            app.fileIdx  = 1;

            try, app.plotFreqPreview(x, fs); catch, end
            app.filePlayer = audioplayer(app.fileData, app.fileFs);
            app.filePlayer.StopFcn = @(src,evt)app.onPlaybackFinished();
            play(app.filePlayer);

            app.prepareProcessing(fs);
            per = max(app.tickFrames*app.frameLen/fs, 0.01);
            app.timerObj = timer('ExecutionMode','fixedSpacing','BusyMode','queue','Period',per,...
                'TimerFcn',@(~,~)app.updateLoopSafe());
            start(app.timerObj);

            set(app.StatusLabel,'String',sprintf('状态: 播放%s...', mode));
        end

        function onTestBeep(app, varargin)
            fsb = 16000; t=(0:fsb-1)'/fsb; beep=0.2*sin(2*pi*1000*t);
            app.playArray(beep, fsb, "测试音");
        end

        function onPlaybackFinished(app)
            try
                app.fileIdx = numel(app.fileData) + 1;
                app.validCount = min(numel(app.ringBuf), numel(app.fileData));
                app.forceOneRedrawProgress();
                if ~isempty(app.fileData)
                    app.finalDecisionOnData(app.fileData, app.fileFs);
                    app.lastClean = app.fileData(:);
                end
            catch ME
                set(app.StatusLabel,'String',['错误: 播放结束刷新失败 - ' ME.message]);
            end
        end

        function forceOneRedrawProgress(app)
            if ~app.isAlive(), return; end
            if app.useFile && strcmp(app.viewMode,"进度")
                curN = min(app.fileIdx-1, numel(app.fileData));
                if curN < 1, return; end
                yShow = app.fileData(1:curN);
                fs = app.fileFs;
                try
                    t = (0:curN-1)/fs;
                    plot(app.UIAxesTime, t, yShow);
                    xlim(app.UIAxesTime,[0 max(1/fs, t(end))]); grid(app.UIAxesTime,'on');
                catch, end
                try
                    seg = yShow(max(1,curN-app.frameLen+1):curN);
                    X = fft(double(seg).*double(app.win), app.NFFT);
                    mag = abs(X(1:numel(app.fAxis))); mag = mag/max(1e-12,max(mag));
                    plot(app.UIAxesFreq, app.fAxis, 20*log10(mag+1e-12), 'LineWidth', 1.2);
                    xlim(app.UIAxesFreq,[0, fs/2]); ylim(app.UIAxesFreq,[-80, 0]); grid(app.UIAxesFreq,'on');
                catch, end
                try
                    if numel(yShow) >= 512
                        [S,F,Tspec] = spectrogram(yShow,256,128,512,fs,'yaxis');
                        imagesc(app.UIAxesSpec, Tspec, F, 20*log10(abs(S)+1e-6));
                        axis(app.UIAxesSpec,'xy'); ylim(app.UIAxesSpec, [0, min(4000, fs/2)]);
                    end
                catch, end
                drawnow;
            else
                try, app.updateLoopCore(); catch, end
            end
        end

        function prepareProcessing(app, fsNew)
            app.fs = fsNew;
            app.fAxis = linspace(0, app.fs/2, floor(app.NFFT/2)+1);
            app.win = hann(app.frameLen,'periodic');
            app.ringBuf = zeros(app.windowSec*app.fs,1,'single'); app.ringPtr = 1;
            if isempty(app.f0Hist), app.f0Hist = zeros(15,1); end
            app.f0Hist(:)=0; app.f0HistPtr=1; app.f0HistFilled=false;
            app.t0 = tic; app.lastPlotT=0; app.lastSpecT=0; app.lastFreqT=0;
            if app.useFile, app.fileIdx = 1; end
            set(app.GenderLabel,'String','性别判定: （等待音频播放完毕）','ForegroundColor',[0.25 0.25 0.25]);
            app.validCount = 0; 
        end

        %% ---------- 主循环 ----------
        function updateLoopSafe(app)
            if ~app.isAlive(), app.safeStopTimersAndAudio(); return; end
            try, app.updateLoopCore(); catch ME
                app.safeStopTimersAndAudio();
                if app.isAlive(), set(app.StatusLabel,'String',['错误: ' ME.message]); end
            end
        end

        function updateLoopCore(app)
            prdFs = app.useFile * app.fileFs + (~app.useFile) * app.fs;
            lastFrame = [];

            if app.compareMode
                drawnow limitrate; return;
            end

            if app.useFile
                base = app.fileIdx;
                if base <= numel(app.fileData)
                    for k=1:app.tickFrames
                        i1 = base + (k-1)*app.frameLen;
                        i2 = i1 + app.frameLen - 1;
                        if i1 > numel(app.fileData), break; end
                        i2 = min(i2, numel(app.fileData));
                        x  = app.fileData(i1:i2);
                        if numel(x)<app.frameLen, x(end+1:app.frameLen,1)=0; end
                        app.pushToRing(x); lastFrame = x;
                    end
                    app.fileIdx = app.fileIdx + app.tickFrames*app.frameLen;
                    if app.fileIdx > numel(app.fileData) + app.frameLen
                        app.fileIdx = numel(app.fileData) + app.frameLen;
                    end
                end
            else
                if isempty(app.adr), return; end
                for k=1:app.tickFrames
                    x = app.adr(); if isempty(x), return; end; x = x(:,1);
                    app.pushToRing(x); lastFrame = x;
                end
            end

            nowT = toc(app.t0);

            % 1) 时域（进度/滚动）
            if nowT - app.lastPlotT >= 1/app.targetFPS && isgraphics(app.UIAxesTime)
                try
                    if app.useFile && strcmp(app.viewMode,"进度")
                        curN = min(app.fileIdx-1, numel(app.fileData));
                        yShow = app.fileData(1:max(curN,1));
                        t = (0:numel(yShow)-1)/prdFs;
                        plot(app.UIAxesTime, t, yShow);
                        xlim(app.UIAxesTime,[0, max(1/prdFs, t(end))]);
                    else
                        yShow = app.getRollingData();
                        if ~isempty(yShow)
                            t = (0:numel(yShow)-1)/prdFs;
                            plot(app.UIAxesTime, t, yShow);
                            if numel(yShow) < app.windowSec*prdFs
                                xlim(app.UIAxesTime, [0, max(1/prdFs, t(end))]);
                            else
                                xlim(app.UIAxesTime, [max(0,t(end)-app.windowSec), t(end)]);
                            end
                        end
                    end
                    grid(app.UIAxesTime,'on');
                catch
                end
                app.lastPlotT = nowT;
            end

            % 2) 幅度谱（当前帧/近帧）
            if nowT - app.lastFreqT >= 1/app.targetFPS && isgraphics(app.UIAxesFreq)
                try
                    if isempty(lastFrame) || ~any(lastFrame)
                        lastFrame = app.getRecentSegment(app.frameLen);
                    end
                    if ~isempty(lastFrame)
                        X = fft(double(lastFrame).*double(app.win), app.NFFT);
                        mag = abs(X(1:numel(app.fAxis)));
                        mag = mag / max(1e-12, max(mag));
                        plot(app.UIAxesFreq, app.fAxis, 20*log10(mag+1e-12), 'LineWidth', 1.2);
                        xlim(app.UIAxesFreq,[0, prdFs/2]); ylim(app.UIAxesFreq,[-80, 0]);
                        grid(app.UIAxesFreq,'on');
                    end
                catch
                end
                app.lastFreqT = nowT;
            end

            % 3) 谱图
            if nowT - app.lastSpecT >= 1/app.targetSpecFPS && isgraphics(app.UIAxesSpec)
                try
                    if app.useFile && strcmp(app.viewMode,"进度")
                        curN = min(app.fileIdx-1, numel(app.fileData));
                        y = double(app.fileData(1:max(curN,1)));
                    else
                        y = double(app.getRollingData());
                    end
                    if numel(y) >= 512
                        [S,F,Tspec] = spectrogram(y,256,128,512,prdFs,'yaxis');
                        imagesc(app.UIAxesSpec, Tspec, F, 20*log10(abs(S)+1e-6));
                        axis(app.UIAxesSpec,'xy');
                        ylim(app.UIAxesSpec, [0, min(4000, prdFs/2)]);
                    end
                catch
                end
                app.lastSpecT = nowT;
            end

            % F0 标签更新
            f0_disp = 0;
            try
                y4f0 = app.getRecentSegment(round(0.12*prdFs));
                [f0v, mask] = app.getF0Track(y4f0, prdFs);
                if any(mask), f0_disp = f0v(find(mask,1,'last')); end
            catch
            end
            app.updateF0HistoryAndLabel(f0_disp);

            drawnow limitrate
        end

        function pushToRing(app, x)
            n = numel(x);
            N = numel(app.ringBuf);
        
            idx = app.ringPtr : min(app.ringPtr+n-1, N);
            app.ringBuf(idx) = x(1:numel(idx));
            left = n - numel(idx);
            if left>0
                app.ringBuf(1:left) = x(end-left+1:end);
            end
        
            app.ringPtr = mod(app.ringPtr + n - 1, N) + 1;
        
            app.validCount = min(N, app.validCount + n);
        end

        %% ---------- 性别判定 ----------
        function finalDecisionOnData(app, x, fs)
            if size(x,2)>1, x = mean(x,2); end
            if string(app.methodChoice)=="机器学习" && app.useML
                app.finalDecisionML(x,fs);
            else
                app.finalDecisionF0(x,fs);
            end
        end

        function finalDecisionF0(app, x, fs)
            try
                [f0,mask] = app.getF0Track(x,fs); v = f0(mask);
                if isempty(v)
                    set(app.GenderLabel,'String','性别判定: 静音/无有效基频（F0）','ForegroundColor',[0.25 0.25 0.25]); return;
                end
                f0med = median(v); thr = app.getThreshold();
                if f0med >= thr
                    set(app.GenderLabel,'String',sprintf('性别判定: 女声（F0） | F0med=%.1fHz, 阈值=%.1fHz',f0med,thr),'ForegroundColor',[0.85 0.2 0.2]);
                else
                    set(app.GenderLabel,'String',sprintf('性别判定: 男声（F0） | F0med=%.1fHz, 阈值=%.1fHz',f0med,thr),'ForegroundColor',[0.2 0.4 0.9]);
                end
            catch ME
                set(app.GenderLabel,'String','性别判定: F0 计算失败'); set(app.StatusLabel,'String',['错误: ' ME.message]);
            end
        end

        function finalDecisionML(app, x, fs)
            try
                if fs~=app.cls.fs, x=resample(x,app.cls.fs,fs); fs=app.cls.fs; end
                sec=app.cls.segSec; if isempty(sec)||sec<=0, sec=2.5; end
                Nseg=round(sec*fs); hopSec=1.25; if isfield(app.cls,'hopAugSec') && app.cls.hopAugSec>0, hopSec=app.cls.hopAugSec; end
                Nh=max(1,round(hopSec*fs)); if numel(x)<Nseg, x=repmat(x,ceil(Nseg/numel(x)),1); end
                starts=1:Nh:max(1,numel(x)-Nseg+1); if isempty(starts), starts=1; end
                pMale=zeros(numel(starts),1,'single');
                for ii=1:numel(starts)
                    s=starts(ii); e=s+Nseg-1; if e>numel(x), xb=x(end-Nseg+1:end); else, xb=x(s:e); end
                    F=extract(app.afePred,xb); f=app.aggregateStats(F);
                    if isfield(app.cls,'usePitchStats') && app.cls.usePitchStats, p10=app.computePitchStats(xb,fs); f=single([f,p10]); end
                    tgt=app.cls.featDimAgg; if size(f,2)<tgt, f(:,end+1:tgt)=0; elseif size(f,2)>tgt, f=f(:,1:tgt); end
                    z=(f-app.cls.mu)./max(app.cls.sig,1e-12);
                    [~,P]=predict(app.cls.svmMdl,z); clsNames=string(app.cls.svmMdl.ClassNames); colMale=find(clsNames=="male",1);
                    pMale(ii)=P(:,colMale);
                end
                alpha=0.6; if isfield(app.cls,'smoothAlpha'), alpha=app.cls.smoothAlpha; end
                p_s=filter(alpha,[1 -(1-alpha)],pMale,pMale(1)*(1-alpha));
                thr=app.mlThr; pMean=mean(p_s); ratioM=mean(p_s>=thr); nM=nnz(p_s>=thr); N=numel(p_s);
                [f0_all,msk]=app.getF0Track(x,fs); vv=f0_all(msk); f0med=0; if ~isempty(vv), f0med=median(vv); end
                strat=string(app.mlStrategy); isMale=false;
                switch strat
                    case "均值", isMale=(pMean>=thr);
                    case "多数投票", isMale=(nM>=(N-nM));
                    case "双指标", isMale=(pMean>=app.mlFemaleBias)||(nM>=(N-nM));
                    otherwise, isMale=(pMean>=thr);
                end
                if isMale && abs(pMean-0.5)<=app.f0GuardBand && f0med>=app.f0GuardHz, isMale=false; end
                if isMale
                    set(app.GenderLabel,'String',sprintf('性别判定: 男声（ML/%s） | μ=%.2f, maleRatio=%.2f (%d/%d), F0med=%.1fHz',char(strat),pMean,ratioM,nM,N,f0med),'ForegroundColor',[0.2 0.4 0.9]);
                else
                    set(app.GenderLabel,'String',sprintf('性别判定: 女声（ML/%s） | μ=%.2f, maleRatio=%.2f (%d/%d), F0med=%.1fHz',char(strat),pMean,ratioM,nM,N,f0med),'ForegroundColor',[0.85 0.2 0.2]);
                end
            catch ME
                set(app.GenderLabel,'String','性别判定: ML 计算失败'); set(app.StatusLabel,'String',['错误: ' ME.message]);
            end
        end

        function [f0,mask]=getF0Track(app,x,fs)
            r=sqrt(mean(x.^2)+eps); xGate=x;
            if r>0
                frm=round(app.f0WinSec*fs); hop=round(app.f0HopSec*fs);
                if numel(x)>=frm
                    w=hann(frm,"periodic"); nFrm=floor((numel(x)-frm)/hop)+1; keep=false(nFrm,1);
                    for i=1:nFrm
                        idx=(i-1)*hop+(1:frm); e=sqrt(mean((x(idx).*w).^2)+eps);
                        if 20*log10(e/(r+eps))>=app.f0MinVoicedRMSdB, keep(i)=true; end
                    end
                    if any(keep)
                        xGate=[]; for i=1:nFrm, if keep(i), idx=(i-1)*hop+(1:frm); xGate=[xGate; x(idx)]; end, end %#ok<AGROW>
                    end
                end
            end
            WL=round(app.f0WinSec*fs); OL=max(0,WL-round(app.f0HopSec*fs));
            try, [f0,~]=pitch(xGate,fs,"WindowLength",WL,"OverlapLength",OL,"Range",app.f0Range,"Method","CEP");
            catch, f0=zeros(0,1); end
            mask=(f0>0);
            if any(mask)
                lf0=log(f0(mask)); k=max(3,round(0.050/app.f0HopSec));
                try, lf0=medfilt1(lf0,k,"truncate"); catch, lf0=movmedian(lf0,k,"Endpoints","shrink"); end
                f0(mask)=exp(lf0);
            end
        end

        function f0med=updateF0HistoryAndLabel(app,f0)
            if isempty(app.f0Hist), app.f0Hist=zeros(15,1); end
            if app.f0HistPtr>numel(app.f0Hist), app.f0HistPtr=1; app.f0HistFilled=true; end
            app.f0Hist(app.f0HistPtr)=f0; app.f0HistPtr=app.f0HistPtr+1;

            if app.f0HistFilled, vals = app.f0Hist(app.f0Hist>0);
            else, k = max(app.f0HistPtr-2,1); vals = app.f0Hist(1:k); vals = vals(vals>0); end

            if isempty(vals), f0med=0; else, f0med=median(vals); end
            set(app.F0Label,'String',sprintf('F0 当前: %.1f Hz | 平滑: %.1f Hz',f0,f0med));
        end

        function f=aggregateStats(~,F)
            mu=mean(F,1); sd=std(F,[],1); md=median(F,1);
            try, q25=quantile(F,0.25,1); q75=quantile(F,0.75,1); catch, q25=prctile(F,25,1); q75=prctile(F,75,1); end
            f=single([mu,sd,md,q25,q75]);
        end
        function p=computePitchStats(app,x,fs)
            [f0,mask]=app.getF0Track(x,fs); if ~any(mask), p=single(zeros(1,10)); return; end
            f0v=max(f0(mask),1); lf0=log(f0v); pvo=nnz(mask)/max(1,numel(f0));
            p=single([mean(lf0),std(lf0),median(lf0),prctile(lf0,25),prctile(lf0,75),min(lf0),max(lf0),pvo,0,0]);
        end

        %% ---------- 噪声/去噪 ----------
        function setNoiseType(app,v), app.noiseType=v; end
        function setNoiseSNR(app,v), if isnan(v), v=0; end, app.noiseSNRdB=v; set(app.SNRField,'String',num2str(v)); end
        function setDenoiseMethod(app,v), app.denoiseMethod=v; end
        function setDenoiseGain(app,v)
            if isnan(v), v = 0; end
            v = max(-12, min(24, v)); app.denoiseGainDB = v; set(app.DenoiseGainField,'String',num2str(v));
        end

        function onAddNoise(app)
            x = app.getCleanRef(); 
            if isempty(x), set(app.StatusLabel,'String','状态: 没有参考音频'); return; end
        
            % 保险：确保参考信号与系统处理采样率一致
            refFs = app.fileFs;            % playArray 里会同步这个值
            if isempty(refFs) || refFs<=0, refFs = app.fs; end
            if refFs ~= app.fs
                x = resample(x, app.fs, refFs);
            end
        
            N = numel(x);
            n = app.synthNoise(N, app.fs, app.noiseType);     % 噪声也在 app.fs 下生成
        
            Px = mean(x.^2)+1e-12; Pn = mean(n.^2)+1e-12;
            k  = sqrt(Px/(Pn*10^(app.noiseSNRdB/10)));
            y  = x + k*n;
            y  = y / max(1, max(abs(y)));
        
            app.lastClean   = x(:);
            app.lastNoisy   = y(:);
            app.lastDenoised = [];
            app.safeRefreshComparePlot();
            set(app.StatusLabel,'String',sprintf('状态: 已添加噪声（%s, SNR=%.1f dB）',app.noiseType,app.noiseSNRdB));
        end

        function onDenoise(app)
            if isempty(app.lastNoisy) || isempty(app.lastClean)
                x=app.getCleanRef(); if isempty(x), set(app.StatusLabel,'String','状态: 没有参考音频'); return; end
                n=app.synthNoise(numel(x),app.fs,app.noiseType); Px=mean(x.^2)+1e-12; Pn=mean(n.^2)+1e-12;
                k=sqrt(Px/(Pn*10^(app.noiseSNRdB/10))); app.lastClean=x(:);
                app.lastNoisy=(x+k*n); app.lastNoisy=app.lastNoisy/max(1,max(abs(app.lastNoisy)));
            end
            y=app.lastNoisy(:);
            switch app.denoiseMethod
                case "智能(按噪声)"
                    z = app.denoiseSmart(y, app.fs, app.noiseType);
                case "谱减法"
                    z = app.denoiseSpectralSubtract_protected(y, app.fs);
                case "软门限谱门控"
                    z = app.denoiseSoftGate_protected(y, app.fs);
                case "维纳(DD)"
                    z = app.denoiseWienerDD(y, app.fs);
                case "Log-MMSE"
                    z = app.denoiseLogMMSE_MS(y, app.fs);
                case "Wavelet"
                    z = app.denoiseWavelet(y, app.fs);
                case "Wiener+MS"
                    z = app.denoiseWiener_MS(y, app.fs);
                otherwise
                    z = app.denoiseWienerDD(y, app.fs);
            end
            z = z(:); if numel(z)>numel(y), z=z(1:numel(y)); end
            z = app.postGain(z, app.lastClean);
            app.lastDenoised=z;
            app.safeRefreshComparePlot();
            set(app.StatusLabel,'String',sprintf('状态: 去噪完成（%s, +%.1f dB）',app.denoiseMethod,app.denoiseGainDB));
        end

        function onPlayNoisy(app)
            if isempty(app.lastNoisy), return; end
            app.playArray(app.lastNoisy, app.fs, "加噪");
        end
        function onPlayDenoised(app)
            if isempty(app.lastDenoised), return; end
            app.playArray(app.lastDenoised, app.fs, "去噪");
        end
        function restoreRealtime(app)
            app.compareMode=false; app.currentMode="实时";
            set(app.StatusLabel,'String','状态: 已恢复实时显示');
        end

        function onViewModeChange(app, src)
            if src.Value==1, app.viewMode="滚动"; else, app.viewMode="进度"; end
        end

        %% ---------- 噪声生成 ----------
        function n=synthNoise(~,N,fs,type)
            type=string(type); n=zeros(N,1);
            switch type
                case "风扇声"
                    f0=120+40*rand(); t=(0:N-1)'/fs;
                    tone=0.6*sin(2*pi*f0*t)+0.2*sin(2*pi*2*f0*t);
                    b=designfilt('lowpassiir','FilterOrder',6,'HalfPowerFrequency',800,'SampleRate',fs);
                    wide=filter(b,randn(N,1)); n=0.7*tone+0.3*(wide/std(wide)+eps);
                case "键盘声"
                    K=max(5,round(N/fs*6));
                    for k=1:K
                        idx=randi([1 max(N-240,1)]); len=randi([80 240]);
                        env=exp(-linspace(0,6,len))'; click=filter([1 -0.95],1,[1; zeros(len-1,1)]);
                        seg=env.*click(1:len);
                        n(idx:min(idx+len-1,N)) = n(idx:min(idx+len-1,N)) + seg(1:min(len,N-idx+1));
                    end
                    n=n/max(1e-9,std(n));
                case "雨声"
                    white=randn(N,1);
                    b=designfilt('highpassiir','FilterOrder',6,'HalfPowerFrequency',800,'SampleRate',fs);
                    hiss=filter(b,white); droplet=zeros(N,1);
                    K=max(10,round(N/fs*20));
                    for k=1:K
                        idx=randi([1 max(N-320,1)]); len=randi([120 320]); env=exp(-linspace(0,8,len))';
                        droplet(idx:min(idx+len-1,N)) = droplet(idx:min(idx+len-1,N)) + 0.6*env(1:min(len,N-idx+1));
                    end
                    n=0.8*hiss/std(hiss)+droplet;
                otherwise
                    n=randn(N,1);
            end
            n=n(:)/max(1,max(abs(n)));
        end

        %% ---------- 去噪实现（完整含智能与专用） ----------
        function z = denoiseSmart(app, y, fs, noiseType)
            noiseType = string(noiseType);
            switch noiseType
                case "风扇声", z = app.denoiseFan(y, fs);
                case "键盘声", z = app.denoiseKeyboard(y, fs);
                case "雨声",   z = app.denoiseRain(y, fs);
                otherwise,     z = app.denoiseWienerDD(y, fs);
            end
            z = app.postGain(z, app.getCleanRef());
        end


        function z=denoiseWienerDD(~,y,fs)
            win=hann(512,'periodic'); hop=256; nfft=1024;
            [S,F,~]=spectrogram(y,win,numel(win)-hop,nfft,fs);
            mag=abs(S); ph=angle(S);
            initFrames=min(20,size(mag,2));
            Nhat=prctile(mag(:,1:initFrames),10,2);
            alphaN=0.9; alphaDD=0.98;
            Gmin=10^(-12/20); Glow=10^(-6/20); fLow=F<220;
            prevGain=ones(size(Nhat)); zSpec=zeros(size(S),'like',S);
            for t=1:size(mag,2)
                Yt=mag(:,t);
                gamma=(Yt.^2)./(Nhat.^2+eps);
                xi=alphaDD*(prevGain.^2).*gamma + (1-alphaDD)*max(gamma-1,0);
                xi=max(xi,1e-3);
                G=xi./(1+xi);
                G=max(G,Gmin); G(fLow)=max(G(fLow),Glow);
                zSpec(:,t)=(G.*Yt).*exp(1j*ph(:,t));
                vad=gamma<1.5;
                Nhat=alphaN*Nhat+(1-alphaN)*(vad.*Yt+(~vad).*Nhat);
                prevGain=G;
            end
            z=istft(zSpec,fs,'Window',win,'OverlapLength',numel(win)-hop,'FFTLength',nfft);
            z=real(z(:));
        end
        function z = denoiseFan(app, y, fs)
            y = y(:);
            win = hann(512,'periodic'); hop = 256; nfft = 1024;
            [S, F, ~] = spectrogram(y, win, numel(win)-hop, nfft, fs);
            mag = abs(S); ph = angle(S);
            init = min(20, size(mag,2));
            Npsd = prctile(mag(:,1:init).^2, 10, 2);
            lambdaMin = Npsd; upMin = 0.9995; downMin = 0.9;

            cv = std(mag,0,2) ./ (mean(mag,2) + eps);
            lineMask = (cv < 0.30) & (F <= 1000);

            Y2 = mag.^2; Z = zeros(size(S),'like',S);
            Gmin = 10^(-12/20); Glow = 10^(-6/20); fLow = F <= 220;

            try
                [f0,mask] = app.getF0Track(y,fs); f0med = median(f0(mask));
            catch, f0med = 0;
            end
            harmMask = false(size(F));
            if f0med > 30
                bw = 40; k = 1;
                while k*f0med <= 1200, harmMask = harmMask | (abs(F - k*f0med) <= bw); k=k+1; end
            end

            for t = 1:size(mag,2)
                Yt2 = Y2(:,t);
                G = Yt2 ./ (Yt2 + Npsd + eps);
                G = G .* (1 - 0.35*lineMask);
                G = max(G, Gmin);
                G(fLow) = max(G(fLow), Glow);
                if any(harmMask), G(harmMask) = max(G(harmMask), 0.80); end
                Z(:,t) = (G .* mag(:,t)) .* exp(1j*ph(:,t));

                gamma = Yt2 ./ (Npsd + eps);
                fast = gamma < 1.5;
                Npsd = 0.85 * Npsd + 0.15 * (fast .* Yt2 + (~fast).*Npsd);
                newMin = min(lambdaMin, Yt2);
                lambdaMin = upMin * lambdaMin + (newMin < lambdaMin) .* (downMin * (newMin - upMin * lambdaMin));
                Npsd = max(min(Npsd, lambdaMin * 1.2), lambdaMin * 0.8);
            end
            z = istft(Z, fs, 'Window', win, 'OverlapLength', numel(win)-hop, 'FFTLength', nfft); z = real(z(:));
            z = app.peakLimit(z,0.98);
        end

         function z = denoiseKeyboard(app, y, fs)
            % 更稳妥：优先 wdenoise（Wavelet Toolbox），失败则回退维纳
            y = y(:);
            if exist('wdenoise','file')==2 && exist('wmaxlev','file')==2
                try
                    lev = max(3, min(7, wmaxlev(numel(y), 'sym8')));
                    z = wdenoise(y, lev, 'Wavelet','sym8', 'DenoisingMethod','Sureshrink', ...
                                 'ThresholdRule','Soft','NoiseEstimate','LevelDependent');
                    % 高频轻整形
                    win = hann(512,'periodic'); hop = 256; nfft = 1024;
                    [S,F,~] = spectrogram(z, win, numel(win)-hop, nfft, fs);
                    mag = abs(S); ph = angle(S);
                    H = ones(size(F)); H(F>3000)=0.90; H(F>6000)=0.78;
                    Z = (mag .* H) .* exp(1j*ph);
                    z = istft(Z, fs, 'Window', win, 'OverlapLength', numel(win)-hop, 'FFTLength', nfft);
                    z = real(z(:));
                    z = app.peakLimit(z,0.98);
                    return;
                catch
                end
            end
            % 兜底
            z = app.denoiseWienerDD(y, fs);
            z = app.peakLimit(z,0.98);
        end

        function z = denoiseRain(app, y, fs)
            y = y(:);
            win = hann(512,'periodic'); hop = 256; nfft = 1024;
            [S, F, ~] = spectrogram(y, win, numel(win)-hop, nfft, fs);
            mag = abs(S); ph = angle(S);
            init = min(20, size(mag,2));
            Npsd = prctile(mag(:,1:init).^2, 10, 2);
            lambdaMin = Npsd; upMin = 0.9995; downMin = 0.9;

            Y2 = mag.^2; Z = zeros(size(S),'like',S);
            Gmin = 10^(-12/20); Glow = 10^(-6/20); fLow = F<=220;
            hf1 = F>=3000 & F<6000; hf2 = F>=6000;

            for t = 1:size(mag,2)
                Yt2 = Y2(:,t);
                G = Yt2 ./ (Yt2 + Npsd + eps);
                G(hf2) = 0.9 * G(hf2);
                G = max(G, Gmin);
                G(fLow) = max(G(fLow), Glow);
                G(hf1) = max(G(hf1), 10^(-9/20));
                G(hf2) = max(G(hf2), 10^(-15/20));
                Z(:,t) = (G .* mag(:,t)) .* exp(1j*ph(:,t));

                gamma = Yt2 ./ (Npsd + eps);
                fast = gamma < 1.5;
                Npsd = 0.85 * Npsd + 0.15 * (fast .* Yt2 + (~fast).*Npsd);
                newMin = min(lambdaMin, Yt2);
                lambdaMin = upMin * lambdaMin + (newMin < lambdaMin) .* (downMin * (newMin - upMin * lambdaMin));
                Npsd = max(min(Npsd, lambdaMin * 1.2), lambdaMin * 0.8);
            end
            z = istft(Z, fs, 'Window', win, 'OverlapLength', numel(win)-hop, 'FFTLength', nfft); z = real(z(:));
            z = app.peakLimit(z,0.98);
        end

        %% ---------- 频谱预览 / 对比 / 增益工具 ----------
        function plotFreqPreview(app,x,fs)
            if ~app.isAlive() || ~isgraphics(app.UIAxesFreq), return; end
            try
                ax=app.UIAxesFreq; cla(ax);
                x = x(:); if isempty(x) || all(x==0), app.safeTitle(ax,'幅度谱'); return; end
                N = min(4096, max(1024, 2^nextpow2(min(numel(x), 4096))));
                w = hann(min(N,numel(x)),'periodic');
                xx=zeros(N,1); xx(1:numel(w))=x(1:numel(w)).*w;
                X=fft(xx); K=floor(N/2)+1; mag=abs(X(1:K)); mag=mag/max(1e-12,max(mag));
                f=(0:K-1)'/N*fs; yv=20*log10(mag+1e-12);
                plot(ax,f,yv,'LineWidth',1.4); grid(ax,'on'); app.safeXLabel(ax,'频率 (Hz)'); app.safeYLabel(ax,'幅度 (dB)');
                lo=prctile(yv,2); hi=prctile(yv,98); if ~isfinite(lo)||~isfinite(hi)||lo==hi, lo=-80; hi=0; end
                ylim(ax,[lo-3,hi+3]); xlim(ax,[0,fs/2]); app.safeTitle(ax,'幅度谱');
            catch, end
        end

        function safeRefreshComparePlot(app)
            try, if app.isAlive(), app.refreshComparePlot(); end, catch, end
        end
        function refreshComparePlot(app)
            if isempty(app.lastClean) && isempty(app.lastNoisy) && isempty(app.lastDenoised), return; end
            app.compareMode=true;
            if app.isAlive() && isgraphics(app.UIAxesTime)
                try
                    cla(app.UIAxesTime); hold(app.UIAxesTime,'on');
                    if ~isempty(app.lastClean)
                        t=(0:numel(app.lastClean)-1)/app.fs; plot(app.UIAxesTime,t,app.lastClean,'-','LineWidth',1.2,'DisplayName','原始');
                    end
                    if ~isempty(app.lastNoisy)
                        t=(0:numel(app.lastNoisy)-1)/app.fs; plot(app.UIAxesTime,t,app.lastNoisy,'--','LineWidth',1.2,'DisplayName','加噪');
                    end
                    if ~isempty(app.lastDenoised)
                        t=(0:numel(app.lastDenoised)-1)/app.fs; plot(app.UIAxesTime,t,app.lastDenoised,'-.','LineWidth',1.4,'DisplayName','去噪');
                    end
                    lg = legend(app.UIAxesTime,'Location','northwestoutside'); try, lg.Box='off'; catch, end
                    hold(app.UIAxesTime,'off'); grid(app.UIAxesTime,'on');
                    app.safeTitle(app.UIAxesTime,'时域波形对比（原始 / 加噪 / 去噪）');
                catch, end
            end
            if ~isempty(app.lastClean) && ~isempty(app.lastNoisy)
                s1=app.estSNR(app.lastClean,app.lastNoisy-app.lastClean);
            else, s1=NaN; end
            if ~isempty(app.lastClean) && ~isempty(app.lastDenoised)
                s2=app.estSNR(app.lastClean,app.lastDenoised-app.lastClean);
            else, s2=NaN; end
            if ~isnan(s1) && ~isnan(s2), set(app.SNRCompareLabel,'String',sprintf('SNR: %.1f dB → %.1f dB',s1,s2));
            elseif ~isnan(s1), set(app.SNRCompareLabel,'String',sprintf('SNR: %.1f dB → -- dB',s1));
            else, set(app.SNRCompareLabel,'String','SNR: -- dB → -- dB'); end
            drawnow limitrate
        end

        function r = speechRMS(~, x)
            x = x(:); if isempty(x), r = 0; return; end
            frm = max(256,  round(0.025*16000)); hop = max(128,  round(0.010*16000));
            n   = floor((numel(x)-frm)/hop)+1; if n<=0, r = sqrt(mean(x.^2)+eps); return; end
            w = hann(frm,'periodic'); rmsv = zeros(n,1);
            for i=1:n, idx=(i-1)*hop+(1:frm); s=x(idx).*w; rmsv(i)=sqrt(mean(s.^2)+eps); end
            k = max(1, round(0.30*numel(rmsv))); rmsv = sort(rmsv,'descend'); r = mean(rmsv(1:k));
        end

        function z = postGain(app, z, ref)
            z = z(:);
            rRefSpeech = 0; rNoisySpeech = 0;
            try, if ~isempty(ref), rRefSpeech = app.speechRMS(ref); end, catch, rRefSpeech = 0; end
            try, if ~isempty(app.lastNoisy), rNoisySpeech = app.speechRMS(app.lastNoisy); end, catch, rNoisySpeech = 0; end
            rRef = max([rRefSpeech, rNoisySpeech, 0]); if rRef < 0.05, rRef = 0.15; end

            rZ = sqrt(mean(z.^2) + eps); if rZ > 0, z = z * (rRef / rZ); end
            targetRMS = max(rRef, 0.12); rZ = sqrt(mean(z.^2) + eps);
            if rZ < targetRMS && rZ > 0, z = z * (targetRMS / rZ); end

            z = z * 10^(app.denoiseGainDB/20);
            pk = max(0.90, 0.98 - 0.02*double(app.denoiseGainDB>9));
            z = app.peakLimit(z, pk);
        end

        function z = peakLimit(~, z, pk), m = max(abs(z)); if m > pk, z = z * (pk/m); end, end
        function snrdb = estSNR(~, x, n), snrdb = 10*log10( (mean(x.^2)+eps) / (mean(n.^2)+eps) ); end

        function x=getCleanRef(app)
            if ~isempty(app.lastClean), x=app.lastClean; return; end
            if ~isempty(app.fileData),  x=app.fileData;  return; end
            x=app.getRollingData();
        end

        function y = getRollingData(app)
            N = numel(app.ringBuf);
            vc = app.validCount;
        
            if vc <= 0
                y = [];
                return;
            end
        
            if vc < N
                y = app.ringBuf(1:vc);
            else
                p = app.ringPtr;
                y = [app.ringBuf(p:end); app.ringBuf(1:p-1)];
            end
        end

        function y=getRecentSegment(app,needN)
            yall=app.getRollingData(); if isempty(yall), y=[]; return; end
            if numel(yall)<needN, y=repmat(yall,ceil(needN/numel(yall)),1); else, y=yall(end-needN+1:end); end
        end

        function onMethodChange(app, varargin)
            strs=get(app.MethodDropDown,'String'); if ischar(strs), strs=cellstr(strs); end
            idx=get(app.MethodDropDown,'Value'); app.methodChoice=string(strs{max(1,min(idx,numel(strs)))});
            set(app.GenderLabel,'String','性别判定: （等待音频播放完毕）','ForegroundColor',[0.25 0.25 0.25]);
        end
        function thr=getThreshold(app)
            s=get(app.ThresholdEditField,'String'); thr=str2double(s);
            if isnan(thr)||~isfinite(thr), thr=165; set(app.ThresholdEditField,'String','165'); end
        end
        function name=getSelectedDevice(app)
            strs=get(app.DeviceDropDown,'String'); if ischar(strs), strs=cellstr(strs); end
            idx=get(app.DeviceDropDown,'Value'); name=strs{max(1,min(idx,numel(strs)))};
        end

        function safeStopTimersAndAudio(app)
            if ~isempty(app.timerObj) && isvalid(app.timerObj)
                try, stop(app.timerObj); catch, end
                try, delete(app.timerObj); catch, end
            end
            app.timerObj = [];
            if ~isempty(app.filePlayer)
                try, stop(app.filePlayer); catch, end
            end
        end

        function alive=isAlive(app)
            alive = ~isempty(app.UIFigure) && isgraphics(app.UIFigure) && ...
                    isgraphics(app.UIAxesTime) && isgraphics(app.UIAxesFreq) && isgraphics(app.UIAxesSpec);
        end

        function safeTitle(~, ax, str)
            if isempty(ax) || ~isgraphics(ax), return; end
            try, ax.Title.String=str; ax.Title.FontWeight='bold'; ax.Title.Interpreter='none';
                ax.Title.PickableParts='none'; ax.Title.HitTest='off'; catch, end
        end
        function safeXLabel(~, ax, str)
            if isempty(ax) || ~isgraphics(ax), return; end
            try, ax.XLabel.String=str; ax.XLabel.Interpreter='none'; ax.XLabel.PickableParts='none'; ax.XLabel.HitTest='off'; catch, end
        end
        function safeYLabel(~, ax, str)
            if isempty(ax) || ~isgraphics(ax), return; end
            try, ax.YLabel.String=str; ax.YLabel.Interpreter='none'; ax.YLabel.PickableParts='none'; ax.YLabel.HitTest='off'; catch, end
        end
        function killAxesInteractions(~, ax)
            if isempty(ax) || ~isgraphics(ax), return; end
            try, if exist('disableDefaultInteractivity','file')==2, disableDefaultInteractivity(ax); end, catch, end
            try, ax.Toolbar = []; catch, end
            try, ax.Interactions = []; catch, end
            try, if isprop(ax,'PickableParts'), ax.PickableParts='none'; end; catch, end
        end
    end
end
