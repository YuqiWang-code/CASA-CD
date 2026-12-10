%% s3_negative_controls.m — S3：负控制（证明结构性限制，而不是报喜）
% N1 单个等距变换：距离与注意力逐元素不变（无法抑制 → 为什么需要融合）。
% N2 融合后不归一化：离开双曲面。
% N3 负权重：离开未来锥（d=1 解析例 + d=8 数值比例）。
% N4 输入相关权重：一般不能被任何固定 M 折叠（拟合残差对比恒权控制）。
% N5 分支内部先归一化、合并时丢弃质量因子：不等价；保留质量因子则精确。
% N6 多个非线性（PLFC 类）分支输出相加：一般不能被单个矩阵折叠。
% N7 超平面法向量相加：(1,2)+(1,-2)=(2,0) 由类空变类时，几何失效。
% 输出 results/negative_controls.csv、results/s3_summary.txt
clear; clc;

BASE = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(BASE));
resdir = fullfile(BASE, 'results');
if ~exist(resdir, 'dir'); mkdir(resdir); end

rows = {};

%% ---------------- N1: single isometry invariance ----------------
for d = [2 8 32]
    st = RandStream('mt19937ar', 'Seed', 3100 + d);
    X = sample_lorentz(d, 48, 2.0, st);
    D0 = lorentz_dist2(X);
    R = lorentz_rotation(rotation_givens(0.7*randn(st, d*(d-1)/2, 1)));
    B = lorentz_boost(1.1*randn(st, d, 1));
    tau = 1.0;
    A0 = softmax_cols(-D0 / (2*tau^2));
    for tag = {'R','B'}
        if strcmp(tag{1}, 'R'); L = R; else; L = B; end
        Y = L * X;
        dd = max(abs(lorentz_dist2(Y) - D0), [], 'all');
        aa = max(abs(softmax_cols(-lorentz_dist2(Y)/(2*tau^2)) - A0), [], 'all');
        rows(end+1, :) = {'N1', sprintf('d=%d %s', d, tag{1}), ...
            'max|d(Yi,Yj)-d(Xi,Xj)|', num_str(dd,'%.3e'), 'expect ~0 (isometry preserves distances)'}; %#ok<SAGROW>
        rows(end+1, :) = {'N1', sprintf('d=%d %s', d, tag{1}), ...
            'max|attn(Y)-attn(X)|', num_str(aa,'%.3e'), 'expect ~0 (attention unchanged)'}; %#ok<SAGROW>
    end
end

%% ---------------- N2: no normalization leaves the hyperboloid ----------------
for d = [2 8 32]
    st = RandStream('mt19937ar', 'Seed', 3200 + d);
    X = sample_lorentz(d, 64, 2.0, st);
    P = ilsr_init_params(d, {'I','BR','BR','RB','RB'}, st, 1.0);
    [Ls, ~] = ilsr_build(P);
    S = ilsr_expand(X, Ls, ones(5,1)/5);
    qq = -sum(S .* (lorentz_J(d+1) * S), 1);
    rows(end+1, :) = {'N2', sprintf('d=%d', d), 'max|q(S)-1|', ...
        num_str(max(abs(qq - 1)), '%.3e'), 'expect O(1): raw sum is off-manifold'}; %#ok<SAGROW>
    rows(end+1, :) = {'N2', sprintf('d=%d', d), 'mean|q(S)-1|', ...
        num_str(mean(abs(qq - 1)), '%.3e'), 'expect O(1)'}; %#ok<SAGROW>
end

%% ---------------- N3: negative weights leave the future cone ----------------
X1 = [1; 0]; X2 = [cosh(2); sinh(2)];
Sneg = 1.0*X1 - 1.0*X2;
rows(end+1, :) = {'N3', 'd=1 analytic', 't(X1-X2)', num_str(Sneg(1),'%.6e'), ...
    'expect < 0: leaves upper sheet'};
rows(end+1, :) = {'N3', 'd=1 analytic', 'q(X1-X2)', ...
    num_str(-Sneg'*lorentz_J(2)*Sneg,'%.6e'), 'expect < 0: outside the cone'};
Sp = 0.5*X1 + 0.5*X2;
rows(end+1, :) = {'N3', 'd=1 positive control', 'q(0.5X1+0.5X2)', ...
    num_str(-Sp'*lorentz_J(2)*Sp, '%.6e'), 'expect >= 1: inside the cone'};
for d = [2 8 32]
    st = RandStream('mt19937ar', 'Seed', 3300 + d);
    X = sample_lorentz(d, 128, 2.0, st);
    B = lorentz_boost(1.2*randn(st, d, 1));
    Sn = 1.25*X - 0.25*(B*X);
    q = -sum(Sn .* (lorentz_J(d+1)*Sn), 1);
    frac = mean(q <= 0 | Sn(1, :) <= 0);
    rows(end+1, :) = {'N3', sprintf('d=%d w=(1.25,-0.25)', d), ...
        'fraction outside cone', num_str(frac,'%.3f'), ...
        'expect > 0: negative weights break the cone'}; %#ok<SAGROW>
end

%% ---------------- N4: input-dependent weights are not a fixed linear map ----------------
m = 2;
Lb = {eye(m), lorentz_boost(1.0)};
th = cosh(1.5);
alpha = 25;
st = RandStream('mt19937ar', 'Seed', 3401);
% 区域 A（t<th）：6 个半径；区域 B（t>th）：4 个半径；交替符号覆盖两个方向
rhoA = linspace(0.15, 1.2, 6)';  rhoB = linspace(2.0, 3.0, 4)';
sgnA = [1; -1; 1; -1; 1; -1];    sgnB = [1; -1; 1; -1];
XA = [cosh(rhoA)'; (sinh(rhoA).*sgnA)'];
XB = [cosh(rhoB)'; (sinh(rhoB).*sgnB)'];
Xall = [XA, XB];
wdyn = @(t) softmax_logits(alpha * [-(t - th); (t - th)]);
Yd = zeros(m, size(Xall, 2));
Yc = zeros(m, size(Xall, 2));
for i = 1:size(Xall, 2)
    Yd(:, i) = ilsr_out(Xall(:, i), Lb, wdyn(Xall(1, i)));
    Yc(:, i) = ilsr_out(Xall(:, i), Lb, [0.5; 0.5]);
end
tr = 1:8; te = 9:10;
Mbar = 0.5*eye(m) + 0.5*lorentz_boost(1.0);   % 恒权下的解析折叠矩阵
res_c_analytic = heldout_err(Mbar, Xall(:, te), Yc(:, te));
res_c = fit_M(Xall(:, tr), Yc(:, tr), Xall(:, te), Yc(:, te), m, st, {Mbar});
[res_d, nrej_d] = fit_M(Xall(:, tr), Yd(:, tr), Xall(:, te), Yd(:, te), m, st, {Mbar});
rows(end+1, :) = {'N4', 'm=2 constant weights', 'analytic fold M=sum w_i L_i', ...
    num_str(res_c_analytic, '%.3e'), 'expect ~1e-15: exact fixed M exists'};
rows(end+1, :) = {'N4', 'm=2 constant weights', 'best fitted M', num_str(res_c,'%.3e'), ...
    'expect ~0: a fixed M exists'};
rows(end+1, :) = {'N4', 'm=2 input-dependent weights', 'best fitted M', num_str(res_d,'%.3e'), ...
    'expect >> 0: no fixed M reproduces the map'};
rows(end+1, :) = {'N4', 'm=2 input-dependent weights', 'rejected held-out points', ...
    sprintf('%d/%d', nrej_d, numel(te)), 'expect > 0: compromise map leaves the cone'};
rows(end+1, :) = {'N4', 'm=2 ratio', 'residual_dyn/residual_const', ...
    num_str(res_d/max(res_c, realmin), '%.3e'), 'expect >> 1'};

%% ---------------- N5: dropping branch masses after inner normalization ----------------
for d = [2 8]
    st = RandStream('mt19937ar', 'Seed', 3500 + d);
    X = sample_lorentz(d, 64, 1.5, st);
    P = ilsr_init_params(d, {'I','BR','BR','RB','RB'}, st, 1.0);
    [Ls, ~] = ilsr_build(P);
    w = ones(5, 1) / 5;
    C = randn(st, d+1, 5);
    C(1, :) = 0.3 * rand(st, 5, 1)';   % 时间分量为正的小扰动
    S = zeros(d+1, size(X, 2));
    Ybr = cell(1, 5); rr = zeros(1, 5, size(X, 2));
    for i = 1:5
        Si = Ls{i}*X + C(:, i);
        qi = -sum(Si .* (lorentz_J(d+1)*Si), 1);
        ri = sqrt(qi);
        Ybr{i} = Si ./ ri;
        rr(1, i, :) = ri;
        S = S + w(i) * Si;
    end
    Ygood = norm_cols(S);
    Ynomass = zeros(d+1, size(X, 2));
    Ymass = zeros(d+1, size(X, 2));
    for i = 1:5
        ri = reshape(rr(1, i, :), 1, []);
        Ynomass = Ynomass + w(i) * Ybr{i};
        Ymass = Ymass + w(i) * (Ybr{i} .* ri);
    end
    Ynomass = norm_cols(Ynomass);
    Ymass = norm_cols(Ymass);
    [md_nm, nrej_nm] = common_maxdiff(Ygood, Ynomass);
    rows(end+1, :) = {'N5', sprintf('d=%d', d), 'max diff on common finite columns', ...
        num_str(md_nm, '%.3e'), 'expect O(1): dropping masses changes the result'}; %#ok<SAGROW>
    rows(end+1, :) = {'N5', sprintf('d=%d', d), 'columns pushed off-cone by mass drop', ...
        sprintf('%d/%d', nrej_nm, size(X, 2)), 'expect > 0: can even leave the manifold'}; %#ok<SAGROW>
    [md_ms, nrej_ms] = common_maxdiff(Ygood, Ymass);
    rows(end+1, :) = {'N5', sprintf('d=%d', d), 'max diff, masses kept', ...
        num_str(md_ms, '%.3e'), 'expect ~1e-15: keeping masses is exact'}; %#ok<SAGROW>
    rows(end+1, :) = {'N5', sprintf('d=%d', d), 'columns pushed off-cone, masses kept', ...
        sprintf('%d/%d', nrej_ms, size(X, 2)), 'expect 0'}; %#ok<SAGROW>
end

%% ---------------- N6: summing nonlinear branch outputs is not foldable ----------------
for d = [1 2]
    m = d + 1;
    st = RandStream('mt19937ar', 'Seed', 3600 + d);
    X = sample_lorentz(d, 40, 1.5, st);
    P = ilsr_init_params(d, {'I','BR','BR','RB','RB'}, st, 0.8);
    [Ls, ~] = ilsr_build(P);
    w = ones(5, 1) / 5;
    Slin = ilsr_expand(X, Ls, w);
    Ylin = norm_cols(Slin);
    Snl = zeros(m, size(X, 2));
    for i = 1:5
        Si = Ls{i} * X;
        rho_i = acosh(max(Si(1, :), 1));
        s = 1 + 0.4*tanh(rho_i - 1);
        Snl = Snl + w(i) * (Si .* s);
    end
    Ynl = norm_cols(Snl);
    tr = 1:2:size(X, 2); te = 2:2:size(X, 2);
    r_lin = fit_M(X(:, tr), Ylin(:, tr), X(:, te), Ylin(:, te), m, st);
    r_nl  = fit_M(X(:, tr), Ynl(:, tr),  X(:, te), Ynl(:, te),  m, st);
    rows(end+1, :) = {'N6', sprintf('d=%d linear branches', d), 'held-out residual', ...
        num_str(r_lin,'%.3e'), 'expect small: a fixed M exists'};
    rows(end+1, :) = {'N6', sprintf('d=%d nonlinear branches', d), 'held-out residual', ...
        num_str(r_nl,'%.3e'), 'expect >> linear: not foldable'};
    rows(end+1, :) = {'N6', sprintf('d=%d ratio', d), 'residual_nl/residual_lin', ...
        num_str(r_nl/max(r_lin, realmin), '%.3e'), 'expect >> 1'};
end

%% ---------------- N7: adding hyperplane normals changes signature ----------------
J2 = lorentz_J(2);
sig = @(v) v' * J2 * v;
n1 = [1; 2]; n2 = [1; -2];
rows(end+1, :) = {'N7', 'n1=(1,2)', 'q(n1)', num_str(sig(n1),'%.3f'), 'expect > 0: spacelike normal'};
rows(end+1, :) = {'N7', 'n2=(1,-2)', 'q(n2)', num_str(sig(n2),'%.3f'), 'expect > 0: spacelike normal'};
rows(end+1, :) = {'N7', 'n1+n2=(2,0)', 'q(n1+n2)', num_str(sig(n1+n2),'%.3f'), ...
    'expect < 0: timelike, no longer a hyperplane normal'};
v = (eye(2) + lorentz_boost(0.5)) * [cosh(1); sinh(1)];
rows(end+1, :) = {'N7', 'matrix fusion control', 'q((I+B)x)', num_str(-v'*J2*v,'%.3f'), ...
    'expect > 0: positive matrix sums stay in the cone'};

write_csv(fullfile(resdir, 'negative_controls.csv'), ...
    {'control','case','metric','value','expectation'}, rows);

fid = fopen(fullfile(resdir, 's3_summary.txt'), 'w');
fprintf(fid, 'S3 negative controls: measured values vs expected direction\n');
fprintf(fid, 'A control passes when the measured value moves in the expected direction.\n\n');
for i = 1:size(rows, 1)
    fprintf(fid, '%-4s %-34s %-46s %-13s %s\n', rows{i,1}, rows{i,2}, rows{i,3}, rows{i,4}, rows{i,5});
end
fclose(fid);
fprintf('S3: %d control measurements -> negative_controls.csv\n', size(rows, 1));

%% ---------------- local functions ----------------
function Y = ilsr_out(X, Ls, w)
S = zeros(size(Ls{1}, 1), size(X, 2));
for i = 1:numel(Ls)
    S = S + w(i) * Ls{i} * X;
end
Y = norm_cols(S);
end

function Y = norm_cols(S)
q = -sum(S .* (lorentz_J(size(S,1)) * S), 1);
r = sqrt(max(q, 0));
Y = S ./ r;
Y(:, ~(q > 0)) = NaN;
end

function A = softmax_cols(Z)
Z = Z - max(Z, [], 1);
E = exp(Z);
A = E ./ sum(E, 1);
end

function e = fit_obj(M, X, Y)
% 任何一列被拒绝（NaN）都重罚；绝不用 omitnan，否则优化器会偏向
% “只拟合少数几列、把其余列推出锥外”的退化解（实测会导致 fminsearch 返回
% 比初值更差的点）。
Ym = norm_cols(M * X);
d = Ym - Y;
bad = ~isfinite(d);
if any(bad(:))
    e = 1e3 * (1 + mean(bad(:)));
    return;
end
e = mean(sum(d.^2, 1));
end

function [e, nrej] = heldout_err(M, X, Y)
Ym = norm_cols(M * X);
d = Ym - Y;
bad = ~isfinite(d);
nrej = sum(any(bad, 1));
if nrej == numel(bad) / size(bad, 1)
    e = NaN; return;   % 全部被拒绝
end
d(:, any(bad, 1)) = [];
e = mean(sqrt(mean(d.^2, 1)));
end

function [r, nrej] = fit_M(Xtr, Ytr, Xte, Yte, m, st, M0s)
% 多起点 Nelder-Mead：归一化使目标对 M 的整体缩放不变，单起点会掉进
% “方向退化”的局部极小（实测从 I 出发只能到 f≈0.37，而解析解为 0）。
if nargin < 7; M0s = {}; end
starts = {reshape(eye(m), [], 1)};
for k = 1:numel(M0s)
    starts{end+1} = reshape(M0s{k}, [], 1); %#ok<AGROW>
end
for trial = 1:20
    starts{end+1} = reshape(eye(m) + 0.6*randn(st, m), [], 1); %#ok<AGROW>
end
opts = optimset('Display','off','MaxFunEvals',8000,'MaxIter',8000, ...
    'TolFun',1e-11,'TolX',1e-11);
best = inf; best_nrej = 0;
for s = 1:numel(starts)
    f = @(p) fit_obj(reshape(p, m, m), Xtr, Ytr);
    p = fminsearch(f, starts{s}, opts);
    [e, nrej] = heldout_err(reshape(p, m, m), Xte, Yte);
    if ~isfinite(e); e = inf; end
    if e < best
        best = e; best_nrej = nrej;
    end
end
r = best; nrej = best_nrej;
end


function [v, nrej] = common_maxdiff(a, b)
bad = ~isfinite(a) | ~isfinite(b);
nrej = sum(any(bad, 1));
if all(bad(:)); v = NaN; return; end
d = abs(a - b);
d(bad) = NaN;
v = max(d(:), [], 'omitnan');
end
