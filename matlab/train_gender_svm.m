function train_gender_svm()
%% ====== 路径与参数 ======
dataRoot   = fullfile(pwd, "data");    % ./data/male, ./data/female
fsTarget   = 16000;
segSec     = 2.5;
hopAugSec  = 1.25;
maxSegPerFile = 4;

% ── 轻量 VAD ──
useVAD         = false;
vadThresh      = 0.006;
vadFrmSec      = 0.020;
vadHopSec      = 0.010;
vadHangFrames  = 6;
minVoicedRatio = 0.10;

% 特征
reqNumMFCC    = 13;
useDelta      = true;
usePitchStats = true;                  %% NEW: 打开 F0 融合

% 校准 & 平滑
doPlattCalib  = true;                 %% NEW: 开启 Platt scaling
smoothAlpha   = 0.6;                  %% NEW: 文件内时间平滑 EMA 系数（0~1，越大越平滑）

rng(2025);

%% ====== 数据仓库（汇总）======
adsAll = audioDatastore(dataRoot, "IncludeSubfolders", true, "LabelSource", "foldernames");
disp(countEachLabel(adsAll));

% ========== 按说话人分组切分 ==========
files  = adsAll.Files;
labels = lower(string(adsAll.Labels));
spk    = arrayfun(@(i) parseSpeakerID(files{i}), (1:numel(files))', 'uni', 1);  % ← 用整段文件名作为说话人ID
T = table(files, categorical(labels), categorical(spk), ...
          'VariableNames', {'file','gender','spk'});
[adsTrain, adsVal, adsTest] = splitBySpeakerWithinGender(T);

assert(isempty(intersect(uniqueSpeakerOf(adsTrain), uniqueSpeakerOf(adsVal))),  'Train/Val 说话人有重叠！');
assert(isempty(intersect(uniqueSpeakerOf(adsTrain), uniqueSpeakerOf(adsTest))), 'Train/Test 说话人有重叠！');
assert(isempty(intersect(uniqueSpeakerOf(adsVal),   uniqueSpeakerOf(adsTest))), 'Val/Test 说话人有重叠！');

%% ====== 帧级特征器 ======
afe = audioFeatureExtractor( ...
    "SampleRate", fsTarget, ...
    "mfcc", true, ...
    "mfccDelta", useDelta, ...
    "mfccDeltaDelta", useDelta);

if isprop(afe, 'mfccNumCoeffs')
    afe.mfccNumCoeffs = reqNumMFCC;
    numMFCC_eff = reqNumMFCC;
else
    numMFCC_eff = 13;
    if reqNumMFCC ~= 13
        warning('当前 MATLAB 版本不支持自定义 MFCC 维数，已用 13 维。');
    end
end

dummy = extract(afe, zeros(round(segSec*fsTarget),1));
featDimPerFrame = size(dummy, 2);

%% === 聚合维度：5统计×帧维 +（可选）10维F0统计 ===
featDimAgg = 5*featDimPerFrame + (usePitchStats*10);  % %% CHG

%% ====== 特征提取（滑窗→VAD→统计汇聚）======
fprintf("Extracting TRAIN features...\n");
[Xtr, ytr, gtr, trFileIdx] = extractSetSliding_withVAD(adsTrain, fsTarget, segSec, hopAugSec, ...
    maxSegPerFile, afe, featDimPerFrame, usePitchStats, featDimAgg, ...
    useVAD, vadThresh, vadFrmSec, vadHopSec, vadHangFrames, minVoicedRatio);

fprintf("Extracting VAL features...\n");
[Xva, yva, gva, vaFileIdx] = extractSetSliding_withVAD(adsVal, fsTarget, segSec, hopAugSec, ...
    maxSegPerFile, afe, featDimPerFrame, usePitchStats, featDimAgg, ...
    useVAD, vadThresh, vadFrmSec, vadHopSec, vadHangFrames, minVoicedRatio);

fprintf("Extracting TEST features...\n");
[Xte, yte, gte, teFileIdx] = extractSetSliding_withVAD(adsTest, fsTarget, segSec, hopAugSec, ...
    maxSegPerFile, afe, featDimPerFrame, usePitchStats, featDimAgg, ...
    useVAD, vadThresh, vadFrmSec, vadHopSec, vadHangFrames, minVoicedRatio);

if isempty(Xtr)
    error('训练集为空：检查 data/male 与 data/female 或调低 VAD 阈值/占比。');
end

%% ====== 训练集统计标准化 ======
mu  = mean(Xtr,1);
sig = std(Xtr,[],1) + 1e-12;
Xtr = (Xtr - mu)./sig;  Xva = (Xva - mu)./sig;  Xte = (Xte - mu)./sig;

%% ====== 类别权重 ======
ytr = categorical(strtrim(lower(string(ytr))));
yva = categorical(strtrim(lower(string(yva))));
yte = categorical(strtrim(lower(string(yte))));
clsOrder = categorical(["female","male"]);
cnt = [sum(ytr==clsOrder(1)) sum(ytr==clsOrder(2))];
wFemale = sum(cnt)/max(1,cnt(1)); wMale = sum(cnt)/max(1,cnt(2));
obsW = zeros(size(ytr));
obsW(ytr==clsOrder(1)) = wFemale;
obsW(ytr==clsOrder(2)) = wMale;

%% ====== 训练 SVM（RBF；组K折贝叶斯优化）======
assert(exist('fitcsvm','file')==2, '需要 Statistics and Machine Learning Toolbox');

cvp = cvpartition(gtr, 'KFold', 5);

fprintf("Training SVM (with grouped bayesopt)...\n");
svmMdl = fitcsvm(Xtr, ytr, ...
    "KernelFunction","rbf", ...
    "Standardize", false, ...
    "BoxConstraint", 1, ...
    "KernelScale", "auto", ...
    "Weights", obsW, ...
    "ClassNames", clsOrder, ...
    "OptimizeHyperparameters", ["BoxConstraint","KernelScale"], ...
    "HyperparameterOptimizationOptions", struct( ...
        "Verbose", 0, ...
        "CVPartition", cvp, ...
        "Repartition", false, ...
        "AcquisitionFunctionName","expected-improvement-plus", ...
        "MaxObjectiveEvaluations", 30));

%% ====== Platt 校准（用验证集拟合后验）======
if doPlattCalib
    fprintf("Fitting posterior (Platt scaling) on VAL...\n");
    svmMdl = fitPosterior(svmMdl, Xva, yva);   %% NEW：模型自带 ScoreTransform
end

%% ====== 评估：片段级（概率 + 标签）======
if doPlattCalib
    [yva_hat, pva] = predict(svmMdl, Xva);        % pva(:,k) 为类后验
    [yte_hat, pte] = predict(svmMdl, Xte);
else
    yva_hat = predict(svmMdl, Xva); pva = [];
    yte_hat = predict(svmMdl, Xte); pte = [];
end

fprintf("\n=== Validation (chunk-level) ===\n");
try, confusionchart(yva, yva_hat); title("Validation Confusion"); catch, disp(confusionmat(yva,yva_hat)); end
vaAcc = mean(yva_hat==yva); fprintf("Val acc = %.2f%%\n", vaAcc*100);

fprintf("\n=== Test (chunk-level) ===\n");
try, confusionchart(yte, yte_hat); title("Test Confusion"); catch, disp(confusionmat(yte,yte_hat)); end
teAcc = mean(yte_hat==yte); fprintf("Test acc = %.2f%%\n", teAcc*100);

%% ====== 文件级：概率 EMA 平滑 + 多数投票 ======
fprintf("\n=== FILE-LEVEL (EMA smoothing + majority vote) ===\n");
if ~isempty(pte) && size(pte,2)==2
    % 类顺序固定为 ["female","male"]，取 male 概率
    probMale = pte(:,2);
else
    % 无校准时，退化用硬判做 0/1 概率
    probMale = double(yte_hat==clsOrder(2));
end

% 对每个文件内的片段序列做 EMA 平滑，再阈值为标签
[yTrueFile, yPredFile] = fileLevelSmoothAndVote(yte, probMale, teFileIdx, clsOrder, smoothAlpha);
disp(confusionmat(yTrueFile, yPredFile, 'Order', clsOrder));
teFileAcc = mean(yTrueFile==yPredFile);
fprintf("File-level Acc = %.2f%%\n", teFileAcc*100);

[~, pva] = predict(svmMdl, Xva);
fprintf('ClassNames = [%s, %s]\n', string(svmMdl.ClassNames(1)), string(svmMdl.ClassNames(2)));
fprintf('Mean P(male) on VAL: male=%.3f, female=%.3f\n', ...
    mean(pva(yva==clsOrder(2),2)), mean(pva(yva==clsOrder(1),2)));

% 2) 看决策分数（未标定的 margin）是否对称
svmMdlNoPost = svmMdl; svmMdlNoPost.ScoreTransform = 'none';
[~,score_va] = predict(svmMdlNoPost, Xva);
fprintf('Margin mean±std: male=%.2f±%.2f | female=%.2f±%.2f\n', ...
    mean(score_va(yva==clsOrder(2))), std(score_va(yva==clsOrder(2))), ...
    mean(score_va(yva==clsOrder(1))), std(score_va(yva==clsOrder(1))));

% 3) 简易可靠性：把 P(male) 分箱，看每箱真实阳性率
pb = pva(:,2);  ybin = (yva==clsOrder(2)); edges = 0:0.1:1;
[~,~,bin] = histcounts(pb, edges);
for b=1:max(bin)
    m = (bin==b); if nnz(m)<10, continue; end
    fprintf('Bin [%0.1f,%0.1f): meanP=%.2f, trueRate=%.2f, n=%d\n', ...
        edges(b),edges(b+1), mean(pb(m)), mean(ybin(m)), nnz(m));
end

%% ====== 保存模型（含特征/数据配置）======
modelInfo.svmMdl          = compact(svmMdl);
modelInfo.mu              = mu;
modelInfo.sig             = sig;
modelInfo.fs              = fsTarget;
modelInfo.numMFCC         = numMFCC_eff;
modelInfo.useDelta        = useDelta;
modelInfo.segSec          = segSec;
modelInfo.hopAugSec       = hopAugSec;
modelInfo.maxSegPerFile   = maxSegPerFile;
modelInfo.usePitchStats   = usePitchStats;
modelInfo.featDimPerFrame = featDimPerFrame;
modelInfo.featDimAgg      = featDimAgg;
modelInfo.classOrder      = clsOrder;
modelInfo.useVAD          = useVAD;
modelInfo.vadThresh       = vadThresh;
modelInfo.vadFrmSec       = vadFrmSec;
modelInfo.vadHopSec       = vadHopSec;
modelInfo.vadHangFrames   = vadHangFrames;
modelInfo.minVoicedRatio  = minVoicedRatio;
modelInfo.groupKey        = "speakerID_from_filename_whole"; % ← 更新说明
modelInfo.featureVersion  = "mfcc(+ΔΔ)+pitch_stats+platt+ema";   %% CHG
modelInfo.smoothAlpha     = smoothAlpha;                         %% NEW

if ~exist("models", "dir"), mkdir("models"); end
save(fullfile("models", "gender_svm.mat"), "modelInfo");
fprintf("\nModel saved to models/gender_svm.mat\n");

% Sanity（泄漏自测）
ytr_shuffled = ytr(randperm(numel(ytr)));
mLeak = fitcsvm(Xtr, ytr_shuffled, "KernelFunction","rbf", ...
    "Standardize", false, "KernelScale","auto","BoxConstraint",1, ...
    "ClassNames", clsOrder);
accLeak = mean(predict(mLeak,Xva)==yva);
fprintf("Sanity(打乱标签后 Val acc)=%.2f%%（应≈50%%）\n", accLeak*100);

end % ====== 主函数结束 ======


%% ====== 工具函数们（整段文件名作为说话人ID） ======
function sid = parseSpeakerID(fullpath)
% 用"整段文件名（不含扩展名）"作为该文件的唯一说话人ID
[~,base,~] = fileparts(fullpath);
sid = string(base);
end

function spkSet = uniqueSpeakerOf(ads)
if isempty(ads.Files)
    spkSet = categorical(strings(0,1)); return;
end
spk = arrayfun(@(i) parseSpeakerID(ads.Files{i}), (1:numel(ads.Files))', 'uni', 1);
spkSet = categorical(unique(spk));
end

function [adsTrain, adsVal, adsTest] = splitBySpeakerWithinGender(T)
rng(2025);
Ftr_all = strings(0,1); Fva_all = strings(0,1); Fte_all = strings(0,1);
for g = categories(T.gender)'
    subT   = T(T.gender==g, :);
    spkLst = categories(removecats(subT.spk));
    spkLst = spkLst(randperm(numel(spkLst)));
    n   = numel(spkLst);
    if n < 3
        warning('性别=%s 说话人仅 %d，建议补充数据；按 7:3 切 Train:Val+Test。', string(g), n);
    end
    nTr = max(1, round(0.70*n));
    nVa = max(1, round(0.15*n));
    spkTr = spkLst(1:nTr);
    spkVa = spkLst(nTr+1 : min(nTr+nVa, n));
    spkTe = spkLst(min(nTr+nVa+1, n):n);
    Ftr_all = [Ftr_all; subT.file(ismember(subT.spk, spkTr))];
    Fva_all = [Fva_all; subT.file(ismember(subT.spk, spkVa))];
    Fte_all = [Fte_all; subT.file(ismember(subT.spk, spkTe))];
end
adsTrain = audioDatastore(cellstr(Ftr_all), "IncludeSubfolders", false);
adsVal   = audioDatastore(cellstr(Fva_all), "IncludeSubfolders", false);
adsTest  = audioDatastore(cellstr(Fte_all), "IncludeSubfolders", false);
adsTrain.Labels = parentFolderLabels(adsTrain.Files);
adsVal.Labels   = parentFolderLabels(adsVal.Files);
adsTest.Labels  = parentFolderLabels(adsTest.Files);
end

function lbl = parentFolderLabels(fileList)
n = numel(fileList); L = strings(n,1);
for i = 1:n
    [parentDir, ~, ~] = fileparts(fileList{i});
    [~, parentName]   = fileparts(parentDir);
    L(i) = string(lower(parentName));
end
lbl = categorical(L);
end

function [X, y, grp, fileIdx] = extractSetSliding_withVAD(ads, fsTarget, segSec, hopAugSec, ...
    maxSegPerFile, afe, featDimPerFrame, usePitchStats, featDimAgg, ...
    useVAD, vadThresh, vadFrmSec, vadHopSec, vadHang, minVR)

reset(ads);
X = zeros(0, featDimAgg, 'single');
y = categorical([]); grp = strings(0,1); fileIdx = [];

segN = round(segSec*fsTarget);
hopN = max(1, round(hopAugSec*fsTarget));
skippedSegments = 0; fileCounter = 0;

while hasdata(ads)
    [x,info] = read(ads); fileCounter = fileCounter + 1;

    fs0 = []; if isfield(info,'SampleRate'), fs0 = info.SampleRate; end
    if isempty(fs0)
        try, ai = audioinfo(info.FileName); fs0 = ai.SampleRate; catch, fs0 = fsTarget; end
    end

    lab = info.Label;
    if size(x,2)>1, x = mean(x,2); end
    if fs0 ~= fsTarget, x = resample(x, fsTarget, fs0); end
    if numel(x) < segN, x = repmat(x, ceil(segN/numel(x)), 1); end

    starts = 1:hopN:(numel(x)-segN+1);
    if isempty(starts), starts = 1; end
    if numel(starts) > maxSegPerFile, starts = starts(1:maxSegPerFile); end

    feats = zeros(numel(starts), 5*featDimPerFrame, 'single');
    addPitch = zeros(numel(starts), 10, 'single');
    good = true(numel(starts),1);

    % 统一用 parseSpeakerID（整段文件名）来标注片段归属
    spkid = parseSpeakerID(info.FileName);

    for i = 1:numel(starts)
        xi = x(starts(i):starts(i)+segN-1);

        if useVAD
            [xi_vad, voicedRatio] = lightVAD(xi, fsTarget, vadThresh, vadFrmSec, vadHopSec, vadHang);
            if voicedRatio < minVR
                good(i) = false; continue;
            end
            if numel(xi_vad) < segN, xi_vad = repmat(xi_vad, ceil(segN/numel(xi_vad)), 1); end
            if numel(xi_vad) > segN
                s0 = floor((numel(xi_vad)-segN)/2)+1; xi = xi_vad(s0:s0+segN-1);
            else
                xi = xi_vad(1:segN);
            end
        end

        Fi = extract(afe, xi);                 % [nFrm x featPerFrm]
        gi = aggregateStats(Fi);               % 1 x (5*featPerFrm)
        gi = pad_or_trunc(gi, 5*featDimPerFrame);
        feats(i,:) = gi;

        if usePitchStats
            try
                % CEP: 对语音场景稳健；Strength 可能部分版本不可用
                try
                    [f0, loc, str] = pitch(xi, fsTarget, ...
                        "WindowLength", round(0.04*fsTarget), ...
                        "OverlapLength", round(0.03*fsTarget), ...
                        "Range",[75 300], "Method","CEP");
                    haveStr = true; %#ok<NASGU>
                catch
                    [f0, loc] = pitch(xi, fsTarget, ...
                        "WindowLength", round(0.04*fsTarget), ...
                        "OverlapLength", round(0.03*fsTarget), ...
                        "Range",[75 300], "Method","CEP");
                    str = zeros(size(f0)); haveStr = false; %#ok<NASGU>
                end
            catch
                try
                    [f0, loc] = pitch(xi, fsTarget);
                    str = zeros(size(f0)); haveStr = false; %#ok<NASGU>
                catch
                    f0 = []; str = []; haveStr = false; %#ok<NASGU>
                end
            end

            if ~isempty(f0)
                vmask = f0 > 0;
                if any(vmask)
                    f0v = max(f0(vmask), 1);
                    lf0 = log(f0v);
                    pvo = nnz(vmask)/numel(f0);
                    vstr = zeros(size(f0)); % 若无 Strength，此处为 0
                    mStr = mean(vstr(:))*0;
                    addPitch(i,:) = single([ ...
                        mean(lf0), std(lf0), median(lf0), qtile(lf0,0.25), qtile(lf0,0.75), ...
                        min(lf0), max(lf0), pvo, mStr, std(vstr(:))*0 ]);
                end
            end
        end
    end

    skippedSegments = skippedSegments + nnz(~good);
    feats = feats(good,:); addPitch = addPitch(good,:);
    if ~any(good), continue; end

    if usePitchStats, block = [feats, addPitch]; else, block = feats; end
    block = pad_or_trunc(block, featDimAgg);
    X = [X; block]; %#ok<AGROW>
    y = [y; repmat(lab, size(block,1), 1)]; %#ok<AGROW>
    grp = [grp; repmat(spkid, size(block,1), 1)]; %#ok<AGROW>
    fileIdx = [fileIdx; repmat(fileCounter, size(block,1), 1)]; %#ok<AGROW>
end

if skippedSegments > 0
    fprintf("Note: skipped %d segments due to low voiced ratio (< %.0f%%)\n", skippedSegments, 100*minVR);
end
end

function [yTrueFile, yPredFile] = fileLevelSmoothAndVote(yChunk, probMale, fileIdx, clsOrder, alpha)
files = unique(fileIdx);
yTrueFile = categorical(strings(numel(files),1));
yPredFile = categorical(strings(numel(files),1));
thr = 0.5;  % 校准后默认 0.5（如需偏保守，可调为 0.55/0.6）

for i = 1:numel(files)
    m = (fileIdx==files(i));
    yy = yChunk(m);
    pm = probMale(m);

    % 真值：以该文件片段中出现最多的标签为准
    vals = categories(yy);
    counts = arrayfun(@(v) sum(yy==v), vals);
    [~,ix] = max(counts);
    yTrueFile(i) = vals(ix);

    % 概率 EMA 平滑
    p_s = zeros(size(pm));
    for k = 1:numel(pm)
        if k==1, p_s(k) = pm(k);
        else,    p_s(k) = alpha*p_s(k-1) + (1-alpha)*pm(k);
        end
    end
    % 阈值 → 片段标签 → 多数投票
    predSeg = repmat(clsOrder(1), size(p_s));      % female
    predSeg(p_s>=thr) = clsOrder(2);               % male
    vals2 = categories(predSeg);
    counts2 = arrayfun(@(v) sum(predSeg==v), vals2);
    [~,ix2] = max(counts2);
    yPredFile(i) = vals2(ix2);
end
end

function [y, ratio] = lightVAD(x, fs, thr, frmSec, hopSec, hang)
frm = round(frmSec*fs); hop = round(hopSec*fs);
if numel(x) < frm, y = x; ratio = double(any(abs(x)>0)); return; end
w = hann(frm,"periodic");
nFrm = floor((numel(x)-frm)/hop)+1;
mask = false(nFrm,1);
for i = 1:nFrm
    idx = (i-1)*hop + (1:frm);
    seg = x(idx).*w;
    e = sqrt(mean(seg.^2));
    mask(i) = (e > thr);
end
if any(mask)
    onIdx = find(mask);
    for i = 1:numel(onIdx)
        s = max(1, onIdx(i)-hang); e = min(nFrm, onIdx(i)+hang);
        mask(s:e) = true;
    end
end
y = [];
for i = 1:nFrm
    if mask(i)
        idx = (i-1)*hop + (1:frm);
        y = [y; x(idx)]; %#ok<AGROW>
    end
end
ratio = nnz(mask)/max(1,nFrm);
end

function f = aggregateStats(F)
mu  = mean(F,1);  sd  = std(F,[],1);
md  = median(F,1);
q25 = qtile(F,0.25);  q75 = qtile(F,0.75);
f = single([mu, sd, md, q25, q75]);
end

function q = qtile(F, p)
try, q = quantile(F, p, 1); catch, q = prctile(F, p*100, 1); end
end

function A = pad_or_trunc(A, targetCols)
c = size(A,2);
if c == targetCols, return; end
if c < targetCols
    A(:, end+1:targetCols) = 0;
else
    A = A(:, 1:targetCols);
end
end
