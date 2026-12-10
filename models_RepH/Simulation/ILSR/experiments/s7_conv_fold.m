%% s7_conv_fold.m — S7：可折叠的 Lorentz 邻域卷积（d=2/4，8×8 特征图）
% 训练态（分支展开）：
%   S_b(p) = sum_{q in Omega_b} a_{b,q} L_{b,q} X_{p+q}
%   Y(p)   = N_L( sum_b w_b S_b(p) )
% 部署态（环境核折叠）：
%   K_q = sum_{b: q in Omega_b} w_b a_{b,q} L_{b,q}
%   Y(p) = N_L( sum_q K_q X_{p+q} )
% 每个 L_{b,q} 是 boost 与 Givens 旋转的复合，逐项检查 L'JL = J 并保持上半支。
% 邻域配置覆盖：3x3、1x3、3x1、1x1、dilation=2 的 3x3，以及多分支重叠配置
% （含 4 个共享同一 3x3 支撑的分支，对应 §10 的 k 个稠密分支场景）。
% 边界填充：复制填充与双曲原点 O=(1,0,...,0) 填充各跑一遍（训练/部署同一种）。
% 报告：FP64/FP32 逐元素最大差、参数、MAC、边界/内部误差、timeit 实测、
%       分支独立归一化但不保留质量的反例、d=64 环境核系数对比。
% 输出：results/s7_fold.csv, results/s7_fold_diag.csv,
%       results/s7_summary.txt, results/s7_conv.png
clear; clc;

BASE = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(BASE));
resdir = fullfile(BASE, 'results');
if ~exist(resdir, 'dir'); mkdir(resdir); end

H = 8;
W = 8;
dims = [2 4];
pad_modes = {'replicate', 'origin'};
dtypes = {'float64', 'float32'};
TOL64 = 1e-10;   % 论文 §9/§12：FP64 折叠一致性门槛
ETA = 0.3;       % 切空间半径（小半径，保证归一化数值稳定）
DIL = 2;

% ---------- 邻域配置：branches 是 cell，每项是该分支的 (dy,dx) 偏移表 ----------
o3    = s7_grid_offsets(1, 1);
o1x3  = [0 -1; 0 0; 0 1];
o3x1  = [-1 0; 0 0; 1 0];
o1x1  = [0 0];
odil  = s7_grid_offsets(1, DIL);

cfgs = { ...
    {'3x3',               {o3}}, ...
    {'1x3',               {o1x3}}, ...
    {'3x1',               {o3x1}}, ...
    {'1x1',               {o1x1}}, ...
    {'dil2_3x3',          {odil}}, ...
    {'multi_3x3_1x3_3x1', {o3, o1x3, o3x1}}, ...
    {'multi_all5',        {o3, o1x3, o3x1, o1x1, odil}}, ...
    {'multi_3x3_x4',      {o3, o3, o3, o3}} ...
};

% M 数值记录：[d, ci, mi, ti, diff, rel, param_expand, param_fold, mac_expand, mac_fold]
M = zeros(0, 10);
D = zeros(0, 6);          % [d, ci, mi, ti, boundary_diff, interior_diff]
rows = {};
diagrows = {};
gerrM = zeros(numel(dims), numel(cfgs));
worst64 = 0;
worst32 = 0;
npass64 = 0;
nrow64 = 0;
t_start = tic;

for di = 1:numel(dims)
    d = dims(di);
    m = d + 1;

    % 数据：8x8 个切空间向量（半径 <= ETA），直接 lift 到 H^d
    st = RandStream('mt19937ar', 'Seed', 9100 + d);
    U = randn(st, d, H*W);
    U = U ./ max(sqrt(sum(U.^2, 1)), realmin);
    X64 = lorentz_lift(U .* (ETA * rand(st, 1, H*W)));

    for ci = 1:numel(cfgs)
        name = cfgs{ci}{1};
        branches = cfgs{ci}{2};
        P = max(abs(vertcat(branches{:})), [], 'all');
        stp = RandStream('mt19937ar', 'Seed', 9200 + 17*d + ci);
        [Ls64, a64, w64, gerr] = s7_branch_params(d, branches, stp, ETA);
        gerrM(di, ci) = gerr;
        [K64, unionOff] = s7_fold_mats(Ls64, a64, w64, branches, m);

        nb = cellfun(@(o) size(o, 1), branches);
        param_expand = sum(nb .* (d*(d+1)/2 + 1)) + numel(branches);
        param_fold = size(unionOff, 1) * m * m;
        mac_expand = H*W * sum(nb) * m * m;
        mac_fold = H*W * size(unionOff, 1) * m * m;

        for mi = 1:numel(pad_modes)
            pad = pad_modes{mi};
            for ti = 1:numel(dtypes)
                dt = dtypes{ti};
                if strcmp(dt, 'float32')
                    X = single(X64);
                    Ls = s7_cast_branches(Ls64, 'single');
                    a = cellfun(@(v) single(v), a64, 'UniformOutput', false);
                    w = single(w64);
                    Kall = cellfun(@(A) single(A), K64, 'UniformOutput', false);
                else
                    X = X64; Ls = Ls64; a = a64; w = w64; Kall = K64;
                end

                Xpad = s7_pad(X, H, W, P, pad);
                [Yexp, ~, ok1] = s7_forward_expand(Xpad, Ls, a, w, branches, m, H, W, P);
                [Yfold, ~, ok2] = s7_forward_fold(Xpad, Kall, unionOff, m, H, W, P);

                diff = max(abs(Yexp(:) - Yfold(:)));
                rel = diff / max(1, max(abs(Yexp(:))));
                if ~(ok1 && ok2)
                    diff = NaN;
                    rel = NaN;
                end

                % 边界（首末行/列）与内部误差
                bmask = false(H, W);
                bmask([1 end], :) = true;
                bmask(:, [1 end]) = true;
                bmask = bmask(:);
                db = max(abs(Yexp(:, bmask) - Yfold(:, bmask)), [], 'all');
                din = max(abs(Yexp(:, ~bmask) - Yfold(:, ~bmask)), [], 'all');

                rows(end+1, :) = {num_str(d), name, dt, pad, ...
                    num_str(diff, '%.3e'), num_str(rel, '%.3e'), ...
                    num_str(param_expand), num_str(param_fold), ...
                    num_str(mac_expand), num_str(mac_fold)}; %#ok<SAGROW>
                diagrows(end+1, :) = {num_str(d), name, dt, pad, ...
                    num_str(db, '%.3e'), num_str(din, '%.3e'), ...
                    num_str(ok1), num_str(ok2)}; %#ok<SAGROW>
                M(end+1, :) = [d, ci, mi, ti, diff, rel, ...
                    param_expand, param_fold, mac_expand, mac_fold]; %#ok<SAGROW>
                D(end+1, :) = [d, ci, mi, ti, db, din]; %#ok<SAGROW>

                if strcmp(dt, 'float64')
                    nrow64 = nrow64 + 1;
                    if diff <= TOL64
                        npass64 = npass64 + 1;
                    end
                    worst64 = max(worst64, diff);
                else
                    worst32 = max(worst32, diff);
                end
            end
        end
        fprintf('S7 d=%d %-20s param %d->%d, mac %d->%d (%.1fs)\n', ...
            d, name, param_expand, param_fold, mac_expand, mac_fold, toc(t_start));
    end
end

%% ---------- timeit：展开前向 vs 折叠前向（同权重、同填充、同输入） ----------
timing = {};
for ci = [1 6 8]
    name = cfgs{ci}{1};
    nb = cellfun(@(o) size(o, 1), cfgs{ci}{2});
    macratio = sum(nb) / size(unique(vertcat(cfgs{ci}{2}{:}), 'rows'), 1);
    for ti = 1:numel(dtypes)
        dt = dtypes{ti};
        c = s7_make_case(4, cfgs{ci}{2}, dt, H, W, 'replicate', 9400 + 10*ci + ti);
        fe = @() s7_forward_expand(c.Xpad, c.Ls, c.a, c.w, cfgs{ci}{2}, c.m, H, W, c.P);
        ff = @() s7_forward_fold(c.Xpad, c.Kall, c.unionOff, c.m, H, W, c.P);
        te = s7_time_min(fe, 3);
        tf = s7_time_min(ff, 3);
        timing{end+1} = sprintf(['timeit  d=4  %dx%d  %-18s %-8s  expand=%8.3f us  ' ...
            'fold=%8.3f us  speedup=%.2fx  mac_ratio=%.2fx'], H, W, name, dt, ...
            1e6*te, 1e6*tf, te/tf, macratio); %#ok<SAGROW>
    end
end

% 折叠矩阵构造（一次性离线）成本
for ci = [1 8]
    name = cfgs{ci}{1};
    c = s7_make_case(4, cfgs{ci}{2}, 'float64', H, W, 'replicate', 9500 + ci);
    tb = s7_time_min(@() s7_fold_mats(c.Ls, c.a, c.w, cfgs{ci}{2}, c.m), 3);
    timing{end+1} = sprintf('timeit  d=4  fold-matrix build  %-18s            %8.3f us', name, 1e6*tb); %#ok<SAGROW>
end

% 更大的 64x64 特征图（同样的核），观察渐进加速比
for ci = [1 8]
    cL = s7_make_case(4, cfgs{ci}{2}, 'float64', 64, 64, 'replicate', 9600 + ci);
    teL = s7_time_min(@() s7_forward_expand(cL.Xpad, cL.Ls, cL.a, cL.w, cfgs{ci}{2}, cL.m, 64, 64, cL.P), 3);
    tfL = s7_time_min(@() s7_forward_fold(cL.Xpad, cL.Kall, cL.unionOff, cL.m, 64, 64, cL.P), 3);
    nb = cellfun(@(o) size(o, 1), cfgs{ci}{2});
    macratio = sum(nb) / size(unique(vertcat(cfgs{ci}{2}{:}), 'rows'), 1);
    timing{end+1} = sprintf(['timeit  d=4  64x64  %-18s %-8s  expand=%8.3f us  ' ...
        'fold=%8.3f us  speedup=%.2fx  mac_ratio=%.2fx'], cfgs{ci}{1}, 'float64', ...
        1e6*teL, 1e6*tfL, teL/tfL, macratio); %#ok<SAGROW>
end

%% ---------- 局部感受野：扰动中心输入，检查影响范围 ----------
rf_lines = {};
for ci = [1 5]
    name = cfgs{ci}{1};
    c = s7_make_case(4, cfgs{ci}{2}, 'float64', H, W, 'replicate', 9700 + ci);
    Y0 = s7_forward_expand(c.Xpad, c.Ls, c.a, c.w, cfgs{ci}{2}, c.m, H, W, c.P);
    Xp = c.Xpad;
    ic = (H/2 + c.P) * (H + 2*c.P) + (H/2 + 1 + c.P);
    Xp(:, ic) = lorentz_lift([0.22; zeros(c.m - 2, 1)]);
    Y1 = s7_forward_expand(Xp, c.Ls, c.a, c.w, cfgs{ci}{2}, c.m, H, W, c.P);
    aff = max(abs(Y1 - Y0), [], 1) > 1e-12;
    [ii, jj] = ind2sub([H W], find(aff));
    rmax = max(max(abs(ii - (H/2 + 1))), max(abs(jj - (W/2 + 1))));
    rf_lines{end+1} = sprintf(['  %-8s receptive-field reach = %d (offset table radius %d), ' ...
        'affected cells = %d'], name, rmax, c.P, numel(ii)); %#ok<SAGROW>
end

%% ---------- 训练/部署填充必须一致：反例（训练复制、部署原点） ----------
cR = s7_make_case(4, {o3}, 'float64', H, W, 'replicate', 9800);
cO = s7_make_case(4, {o3}, 'float64', H, W, 'origin', 9800);
YexpR = s7_forward_expand(cR.Xpad, cR.Ls, cR.a, cR.w, {o3}, cR.m, H, W, cR.P);
YfoldO = s7_forward_fold(cO.Xpad, cO.Kall, cO.unionOff, cO.m, H, W, cO.P);
bmask = false(H, W);
bmask([1 end], :) = true;
bmask(:, [1 end]) = true;
bmask = bmask(:);
pad_mismatch_full = max(abs(YexpR(:) - YfoldO(:)));
pad_mismatch_in = max(abs(YexpR(:, ~bmask) - YfoldO(:, ~bmask)), [], 'all');

%% ---------- 负控制：分支独立归一化但丢弃质量 ----------
cN = s7_make_case(4, cfgs{7}{2}, 'float64', H, W, 'replicate', 9900);
Sb = s7_branch_sums(cN.Xpad, cN.Ls, cN.a, cfgs{7}{2}, cN.m, H, W, cN.P);
B = numel(Sb);
Ssum = zeros(cN.m, H*W);
for b = 1:B
    Ssum = Ssum + cN.w(b) * Sb{b};
end
[Ydir, ~, ~] = lorentz_normalize(Ssum);
Yunit = zeros(cN.m, H*W);
mass = zeros(B, H*W);
Jm = lorentz_J(cN.m);
for b = 1:B
    [Yb, ~, ~] = lorentz_normalize(Sb{b});
    Yunit = Yunit + cN.w(b) * Yb;
    mass(b, :) = sqrt(max(-sum(Sb{b} .* (Jm * Sb{b}), 1), 0));
end
[Yunit, ~, ~] = lorentz_normalize(Yunit);
unit_mass_diff = max(abs(Ydir(:) - Yunit(:)));
mass_ratio = max(mass, [], 1) ./ max(min(mass, [], 1), realmin);

%% ---------- 可选图：d=2 输入/输出 Poincare 半径 ----------
try
    cP = s7_make_case(2, {o3}, 'float64', H, W, 'replicate', 9950);
    [YP, ~, ~] = s7_forward_fold(cP.Xpad, cP.Kall, cP.unionOff, cP.m, H, W, cP.P);
    rho_in = acosh(max(cP.X(1, :), 1));
    rho_out = acosh(max(YP(1, :), 1));
    figure('Visible', 'off');
    subplot(1, 2, 1);
    imagesc(reshape(tanh(rho_in/2), H, W)); axis image; colorbar;
    title('input Poincare radius');
    subplot(1, 2, 2);
    imagesc(reshape(tanh(rho_out/2), H, W)); axis image; colorbar;
    title('3x3 folded output radius');
    print(gcf, '-dpng', '-r120', fullfile(resdir, 's7_conv.png'));
    close(gcf);
catch err
    fprintf('S7 figure skipped: %s\n', err.message);
end

%% ---------- 写 CSV ----------
header = {'d','config','dtype','pad','max_abs_diff','rel_diff', ...
    'param_expand','param_fold','mac_expand','mac_fold'};
write_csv(fullfile(resdir, 's7_fold.csv'), header, rows);

diagheader = {'d','config','dtype','pad','boundary_max_diff', ...
    'interior_max_diff','expand_ok','fold_ok'};
write_csv(fullfile(resdir, 's7_fold_diag.csv'), diagheader, diagrows);

%% ---------- summary ----------
fid = fopen(fullfile(resdir, 's7_summary.txt'), 'w');
if fid < 0; error('s7:open', 'cannot open s7_summary.txt'); end
fprintf(fid, 'S7 foldable Lorentz neighborhood convolution (d=2,4; %dx%d map)\n', H, W);
fprintf(fid, 'generated: %s\n', datestr(now, 31));
fprintf(fid, 'training form : S_b(p)=sum_{q in Omega_b} a_{b,q} L_{b,q} X_{p+q}; Y=N_L(sum_b w_b S_b)\n');
fprintf(fid, 'deployment    : K_q=sum_{b:q in Omega_b} w_b a_{b,q} L_{b,q}; Y=N_L(sum_q K_q X_{p+q})\n');
fprintf(fid, 'geometry      : L_{b,q} = boost(0.3*randn) * rotation(Givens(0.5*randn)); L''JL=J checked\n');
fprintf(fid, 'data          : %dx%d cells, lift of tangent vectors with radius <= %.2f\n', H, W, ETA);
fprintf(fid, 'configs       : ');
for ci = 1:numel(cfgs)
    fprintf(fid, '%s(%d offsets) ', cfgs{ci}{1}, sum(cellfun(@(o) size(o,1), cfgs{ci}{2})));
end
fprintf(fid, '\n\n');

fprintf(fid, 'FP64 fold rows within %.0e: %d/%d, worst = %.3e\n', TOL64, npass64, nrow64, worst64);
fprintf(fid, 'FP32 (single) worst elementwise fold difference = %.3e\n', worst32);
fprintf(fid, 'max Lorentz group error over all transforms = %.3e\n', max(gerrM(:)));

fprintf(fid, '\n%-4s %-20s %8s %9s %12s %12s %10s %10s %10s %10s\n', ...
    'd','config','paramExp','paramFold','macExpand','macFold', ...
    'fp64_rep','fp64_ori','fp32_rep','fp32_ori');
for di = 1:numel(dims)
    d = dims(di);
    for ci = 1:numel(cfgs)
        se = M(:,1) == d & M(:,2) == ci & M(:,3) == 1 & M(:,4) == 1;
        so = M(:,1) == d & M(:,2) == ci & M(:,3) == 2 & M(:,4) == 1;
        sr = M(:,1) == d & M(:,2) == ci & M(:,3) == 1 & M(:,4) == 2;
        su = M(:,1) == d & M(:,2) == ci & M(:,3) == 2 & M(:,4) == 2;
        fprintf(fid, '%-4d %-20s %8d %9d %12d %12d %10.2e %10.2e %10.2e %10.2e\n', ...
            d, cfgs{ci}{1}, M(se,7), M(se,8), M(se,9), M(se,10), ...
            M(se,5), M(so,5), M(sr,5), M(su,5));
    end
end
fprintf(fid, 'note: param_expand = sum_b |Omega_b|*(d(d+1)/2 + 1) + B (Lorentz generators + a + w);\n');
fprintf(fid, '      param_fold   = |union Omega| * (d+1)^2 (dense deployed environment kernels).\n');
fprintf(fid, '      mac_expand   = |Omega|*H*W*(d+1)^2 per branch sum; mac_fold = |union|*H*W*(d+1)^2.\n');
fprintf(fid, '      normalization O(H*W*(d+1)) is not counted in MAC (same on both paths).\n');

fprintf(fid, '\nboundary (first/last row/col) vs interior fold error, FP64 (replicate):\n');
fprintf(fid, '%-4s %-20s %12s %12s\n', 'd','config','boundary','interior');
for di = 1:numel(dims)
    for ci = 1:numel(cfgs)
        s = D(:,1) == dims(di) & D(:,2) == ci & D(:,3) == 1 & D(:,4) == 1;
        fprintf(fid, '%-4d %-20s %12.2e %12.2e\n', dims(di), cfgs{ci}{1}, D(s,5), D(s,6));
    end
end

fprintf(fid, '\ntimeit (median; identical weights/input/padding on both paths):\n');
for i = 1:numel(timing)
    fprintf(fid, '%s\n', timing{i});
end
fprintf(fid, '  note: speedup is measured wall clock (gathers + matmuls + normalization);\n');
fprintf(fid, '        mac_ratio = sum_b |Omega_b| / |union Omega| is the formula MAC ratio.\n');
fprintf(fid, '        Single-branch configs have mac_ratio=1, so folding cannot cut their MAC;\n');
fprintf(fid, '        the gain appears only when several branches share offsets (multi_3x3_x4: 4x).\n');
fprintf(fid, '        estimator: minimum of 3 timeit medians per cell (shared host, background load);\n');
fprintf(fid, '        at 8x8 the per-call gather overhead dominates; 64x64 shows the asymptotic trend.\n');

fprintf(fid, '\nlocal structure check (d=4, FP64, perturb the center input cell):\n');
for i = 1:numel(rf_lines)
    fprintf(fid, '%s\n', rf_lines{i});
end
fprintf(fid, '  (a compact kernel only changes outputs inside its receptive field; fold keeps this exactly)\n');

fprintf(fid, '\npadding consistency (d=4, 3x3, identical weights):\n');
fprintf(fid, '  replicate train vs origin deploy: max diff = %.3e (full map), %.3e (interior)\n', ...
    pad_mismatch_full, pad_mismatch_in);
fprintf(fid, '  -> training and deployment MUST use the same padding rule.\n');

fprintf(fid, '\nnegative control (branch-wise normalize, mass dropped; d=4, multi_all5):\n');
fprintf(fid, '  max |Y_direct - Y_unit_mass| = %.3e\n', unit_mass_diff);
fprintf(fid, '  branch mass ratio max_b m_b / min_b m_b: median %.3f, max %.3f\n', ...
    median(mass_ratio), max(mass_ratio));
fprintf(fid, '  -> unit-mass branch normalization is not the direct sum; mass m_b must be kept\n');
fprintf(fid, '     and cannot be represented by one folded environment kernel.\n');

fprintf(fid, '\nd=64 analytic cost of one 3x3 folded environment kernel:\n');
fprintf(fid, '  coefficients 9*65^2 = %d\n', 9*65^2);
fprintf(fid, '  DW3 (64 channels, 3x3, no bias): 9*64 = %d coefficients; ratio = %.2fx\n', ...
    9*64, (9*65^2) / (9*64));
fprintf(fid, '  per 8x8 map MAC: folded = %d, DW3 = %d, ratio = %.2fx\n', ...
    64*9*65^2, 64*9*64, (9*65^2) / (9*64));
fprintf(fid, '  -> folding is exact but heavyweight at d=64; d=64 is therefore not deployed naively.\n');

fprintf(fid, '\noutputs: results/s7_fold.csv (%d data rows), results/s7_fold_diag.csv (%d data rows)\n', ...
    size(rows, 1), size(diagrows, 1));
fprintf(fid, 'run from: %s\n', BASE);
fprintf(fid, 'command : timeout 900 matlab -batch "addpath(genpath(pwd)); s7_conv_fold"\n');
fprintf(fid, 'elapsed in MATLAB: %.1f s\n', toc(t_start));
fclose(fid);

fprintf('S7 done: %d rows, FP64 worst %.3e (%d/%d pass), FP32 worst %.3e, %.1f s\n', ...
    size(rows, 1), worst64, npass64, nrow64, worst32, toc(t_start));

% =====================================================================
% local functions
% =====================================================================
function off = s7_grid_offsets(r, dil)
% Square neighborhood offsets (dy,dx), dilation dil.
v = dil * (-r:r);
[DX, DY] = meshgrid(v, v);
off = [DY(:), DX(:)];
end

function [Ls, a, w, gerr] = s7_branch_params(d, branches, stream, eta)
% One legal Lorentz transform per (branch, offset) plus positive weights.
m = d + 1;
B = numel(branches);
Ls = cell(B, 1);
a = cell(B, 1);
gerr = 0;
nk = d*(d-1)/2;
for b = 1:B
    nb = size(branches{b}, 1);
    Ls{b} = cell(nb, 1);
    for k = 1:nb
        bv = eta * randn(stream, d, 1);
        if nk == 0
            R = eye(d);
        else
            R = rotation_givens(0.5 * randn(stream, nk, 1));
        end
        L = lorentz_boost(bv) * lorentz_rotation(R);
        Ls{b}{k} = L;
        gerr = max(gerr, max(abs(L' * lorentz_J(m) * L - lorentz_J(m)), [], 'all'));
    end
    av = 0.2 + abs(randn(stream, nb, 1));
    a{b} = av / sum(av);
end
w = 0.5 + abs(randn(stream, B, 1));
w = w / sum(w);
end

function [K, unionOff] = s7_fold_mats(Ls, a, w, branches, m)
% Fold branch-offset transforms into one environment kernel per union offset.
% Offset lookup uses the index output of unique (no repeated ismember calls).
alloff = vertcat(branches{:});
[unionOff, ~, ic] = unique(alloff, 'rows', 'stable');
Q = size(unionOff, 1);
K = cell(Q, 1);
for j = 1:Q
    K{j} = zeros(m, m, 'like', w);
end
g = 0;
for b = 1:numel(branches)
    for k = 1:size(branches{b}, 1)
        g = g + 1;
        j = ic(g);
        K{j} = K{j} + w(b) * a{b}(k) * Ls{b}{k};
    end
end
end

function Ls = s7_cast_branches(Ls, cls)
for b = 1:numel(Ls)
    for k = 1:numel(Ls{b})
        Ls{b}{k} = cast(Ls{b}{k}, cls);
    end
end
end

function Xpad = s7_pad(X, H, W, P, mode)
% Replicate boundary or hyperbolic origin O=(1,0,...,0). Never zero padding.
m = size(X, 1);
Hp = H + 2*P;
Wp = W + 2*P;
X3 = reshape(X, m, H, W);
if strcmp(mode, 'replicate')
    rows = min(max((1:Hp) - P, 1), H);
    cols = min(max((1:Wp) - P, 1), W);
    Xpad = reshape(X3(:, rows, cols), m, Hp*Wp);
elseif strcmp(mode, 'origin')
    O = zeros(m, 1, 'like', X);
    O(1) = 1;
    Xpad = repmat(O, 1, Hp*Wp);
    rows = (1:H) + P;
    cols = (1:W) + P;
    idx = (cols - 1) * Hp + rows';
    Xpad(:, idx(:)) = X;
else
    error('s7_pad:mode', 'unknown pad mode %s', mode);
end
end

function Xq = s7_gather(Xpad, off, P, H, W)
% Columns of X_{p+q} for all p, from the padded map.
Hp = H + 2*P;
rows = (1:H) + P + off(1);
cols = (1:W) + P + off(2);
idx = (cols - 1) * Hp + rows';
Xq = Xpad(:, idx(:));
end

function Sb = s7_branch_sums(Xpad, Ls, a, branches, m, H, W, P)
B = numel(branches);
Sb = cell(B, 1);
for b = 1:B
    acc = zeros(m, H*W, 'like', Xpad);
    for k = 1:size(branches{b}, 1)
        Xq = s7_gather(Xpad, branches{b}(k, :), P, H, W);
        acc = acc + a{b}(k) * (Ls{b}{k} * Xq);
    end
    Sb{b} = acc;
end
end

function [Y, S, ok] = s7_forward_expand(Xpad, Ls, a, w, branches, m, H, W, P)
% Training-time forward: explicit branch expansion.
Sb = s7_branch_sums(Xpad, Ls, a, branches, m, H, W, P);
S = zeros(m, H*W, 'like', Xpad);
for b = 1:numel(Sb)
    S = S + w(b) * Sb{b};
end
[Y, ~, ok] = lorentz_normalize(S);
end

function [Y, S, ok] = s7_forward_fold(Xpad, Kall, unionOff, m, H, W, P)
% Deployment-time forward: one folded environment kernel per offset.
S = zeros(m, H*W, 'like', Xpad);
for j = 1:numel(Kall)
    Xq = s7_gather(Xpad, unionOff(j, :), P, H, W);
    S = S + Kall{j} * Xq;
end
[Y, ~, ok] = lorentz_normalize(S);
end

function c = s7_make_case(d, branches, dt, H, W, padmode, seed)
% Build one reproducible case (data, transforms, folded kernels, padded map).
m = d + 1;
st = RandStream('mt19937ar', 'Seed', seed);
U = randn(st, d, H*W);
U = U ./ max(sqrt(sum(U.^2, 1)), realmin);
X = lorentz_lift(U .* (0.3 * rand(st, 1, H*W)));
stp = RandStream('mt19937ar', 'Seed', seed + 101);
[Ls, a, w, gerr] = s7_branch_params(d, branches, stp, 0.3);
[K, unionOff] = s7_fold_mats(Ls, a, w, branches, m);
P = max(abs(vertcat(branches{:})), [], 'all');
if strcmp(dt, 'float32')
    X = single(X);
    Ls = s7_cast_branches(Ls, 'single');
    a = cellfun(@(v) single(v), a, 'UniformOutput', false);
    w = single(w);
    for j = 1:numel(K)
        K{j} = single(K{j});
    end
end
c = struct();
c.m = m;
c.P = P;
c.X = X;
c.Xpad = s7_pad(X, H, W, P, padmode);
c.Ls = Ls;
c.a = a;
c.w = w;
c.Kall = K;
c.unionOff = unionOff;
c.gerr = gerr;
end

function t = s7_time_min(f, nrep)
% timeit returns a median over many inner repetitions; take the minimum of
% nrep such medians to suppress transient load on this shared host.
t = inf;
for r = 1:nrep
    t = min(t, timeit(f));
end
end
