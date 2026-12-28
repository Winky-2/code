%% C2_fold_metrics.m
% 從 C1_pxToMm_GPR.m 的輸出計算：每折指標（論文 Table 3b）＋ 扣 0.5 mm 前後對照
% 輸出 xlsx：每折指標 / 扣除前後對照
clear; clc;

IN_XLSX  = '預測結果與評估指標_kfold_GPR_nnunet_mask幾何_長邊正規化_年齡性別.xlsx';  % ← 改成實際檔名
SHEET    = '所有牙齒預測結果';
TOL_MM   = 1.0;
OUT_XLSX = 'C2_fold_metrics.xlsx';

T = readtable(IN_XLSX, 'Sheet', SHEET, 'VariableNamingRule', 'preserve');
fold = T.('摺別');
y    = T.('實際長度_mm');
yRaw = T.('模型預測_mm');      % 扣 0.5 mm 前
yCal = T.('校正後預測_mm');    % 扣 0.5 mm 後
N    = numel(y);

% 檢查：校正後 = 扣除前 - 0.5
fprintf('校正後 - 扣除前 平均差 = %.4f mm（應為 -0.5）\n', mean(yCal - yRaw));

%% 每折指標（誤差 = 預測 - 實際，負值 = 偏短）
folds = unique(fold);
K = numel(folds);
nTe = zeros(K,1); nTr = nTe; MAE = nTe; RMSE = nTe; Bias = nTe; Ideal = nTe;
for k = 1:K
    m = fold == folds(k);
    e = yCal(m) - y(m);
    nTe(k)   = sum(m);
    nTr(k)   = N - nTe(k);
    MAE(k)   = mean(abs(e));
    RMSE(k)  = sqrt(mean(e.^2));
    Bias(k)  = mean(e);
    Ideal(k) = 100 * mean(abs(e) <= TOL_MM);
end
Tf = table(folds, nTr, nTe, MAE, RMSE, Bias, Ideal, ...
    'VariableNames', {'Fold','Train_n','Test_n','MAE_mm','RMSE_mm','Bias_mm','IdealRate_pct'});

eAll = yCal - y;
pooled = [mean(abs(eAll)), sqrt(mean(eAll.^2)), mean(eAll), 100*mean(abs(eAll) <= TOL_MM)];
msd    = [mean(MAE) std(MAE); mean(RMSE) std(RMSE); mean(Bias) std(Bias); mean(Ideal) std(Ideal)];

disp(Tf);
fprintf('Mean ± SD : MAE %.3f ± %.3f | RMSE %.3f ± %.3f | Bias %.3f ± %.3f | Ideal %.1f ± %.1f\n', msd');
fprintf('Pooled    : MAE %.3f | RMSE %.3f | Bias %.3f | Ideal %.1f  (應為 0.986 / 1.256 / -0.408 / 55.8)\n', pooled);
fprintf('Fold MAE 範圍 %.3f – %.3f mm；Bias 為負的折數 %d / %d\n', min(MAE), max(MAE), sum(Bias < 0), K);
fprintf('檢查：依折大小加權的 MAE 平均 = %.3f（應等於 pooled MAE）\n', sum(MAE .* nTe) / N);

%% 扣除 0.5 mm 前後對照
eRaw = yRaw - y;
Toff = table({'扣除前';'扣除後'}, ...
    [mean(abs(eRaw)); mean(abs(eAll))], ...
    [mean(eRaw); mean(eAll)], ...
    [100*mean(eRaw > 0); 100*mean(eAll > 0)], ...
    [100*mean(abs(eRaw) <= TOL_MM); 100*mean(abs(eAll) <= TOL_MM)], ...
    'VariableNames', {'Setting','MAE_mm','Bias_mm','Overestimate_pct','IdealRate_pct'});
disp(Toff);

writetable(Tf,   OUT_XLSX, 'Sheet', '每折指標');
writetable(Toff, OUT_XLSX, 'Sheet', '扣除前後對照');
fprintf('已輸出 %s\n', OUT_XLSX);
