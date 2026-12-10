%% s4_selectivity.m — S4：层变换的选择性与“单一温度不可补偿”
% 4.1 收缩曲线：同类内距离 s(rho,phi) = d(Lx,Ly)/d(x,y)，rho 与方位角 phi 的函数
%     —— 展示“随半径收缩”与“随方向各向异性”两个性质；
% 4.2 单一温度不可补偿：把 ILSR 注意力与“同一批双曲距离 + 单一温度 softmax”
%     做 KL / 最大差比较（温度在网格上最优拟合），再与欧氏环境距离版对比；
% 4.3 Poincaré 圆盘图：boost 前后极坐标网格（d=2），显示径向压缩；
% 4.4 正控制：秩 1 投影 diag(1,0,...) 在双曲与欧氏两图中同样退化（→ 非实现 bug）；
%     对照：Lorentz boost 在双曲图中距离不变（h≡1），在欧氏环境图中却非正交（e≠1）。
% 输出 results/selectivity.csv、results/temperature_fit.csv、
%      results/s4_selectivity.png、results/s4_poincare.png、results/s4_summary.txt
clear; clc;

BASE = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(BASE));
resdir = fullfile(BASE, 'results');
if ~exist(resdir, 'dir'); mkdir(resdir); end

selrows = {};
temprows = {};
summ = {};   % 文本行

%% ---------------- 4.1 contraction curves ----------------
dsel = 2;                       % 2D 平面上取点，boost 沿 u1 方向
cfgs = {};
cfgs{end+1} = {'I', {}};
for bb = [0.5 1.0 2.0]
    cfgs{end+1} = {sprintf('boost(b=%.1f)', bb), {lorentz_boost([bb; 0])}}; %#ok<SAGROW>
end
st0 = RandStream('mt19937ar', 'Seed', 4101);
P3 = ilsr_init_params(dsel, {'BR','RB','BR'}, st0, 0.7);
L3 = ilsr_build(P3);
cfgs{end+1} = {'composite3', L3};

rhos = [0.05 0.1 0.2 0.5 1 1.5 2 3 4 5 6];
thetas = [pi/6 pi/3 pi/2];
phis = [0 pi/4 pi/2];
for ci = 1:numel(cfgs)
    name = cfgs{ci}{1}; Lset = cfgs{ci}{2};
    if isempty(Lset)
        L = {eye(dsel+1)};
    else
        L = Lset;
    end
    for phi = phis
        for th = thetas
            for rho = rhos
                % 两个点位于同一半径 rho，角间隔 th，pair 的中心方向与 boost 轴夹角 phi
                a1 = phi + th/2; a2 = phi - th/2;
                x = [cosh(rho); sinh(rho)*[cos(a1); sin(a1)]];
                y = [cosh(rho); sinh(rho)*[cos(a2); sin(a2)]];
                X = [x y];
                S = zeros(dsel+1, 2);
                for i = 1:numel(L)
                    S = S + (1/numel(L)) * (L{i} * X);
                end
                Y = norm_cols(S);
                d0 = lorentz_dist(X);
                d1 = lorentz_dist(Y);
                s = d1(1, 2) / max(d0(1, 2), realmin);
                selrows(end+1, :) = {sprintf('d=%d', dsel), name, ...
                    sprintf('%.2f', rho), sprintf('%.2f', phi), sprintf('%.2f', th), ...
                    sprintf('%.6e', d0(1,2)), sprintf('%.6e', d1(1,2)), sprintf('%.6e', s)}; %#ok<SAGROW>
            end
        end
    end
end
write_csv(fullfile(resdir, 'selectivity.csv'), ...
    {'dim','config','rho','phi','theta','d_before','d_after','ratio'}, selrows);

% 汇总：每个 config 的收缩范围
for ci = 1:numel(cfgs)
    name = cfgs{ci}{1};
    idx = strcmp(selrows(:,2), name) & abs(cellfun(@str2double, selrows(:,4))) < 1e-6 ...
          & abs(cellfun(@str2double, selrows(:,5)) - pi/3) < 1e-2;
    vals = cellfun(@str2double, selrows(idx, 8));
    rr = cellfun(@str2double, selrows(idx, 3));
    [vmin, imin] = min(vals); [vmax, imax] = max(vals);
    summ{end+1} = sprintf('%-14s min ratio %.3e at rho=%.2f | max ratio %.3e at rho=%.2f', ...
        name, vmin, rr(imin), vmax, rr(imax));
end

% 各向异性：同一 rho 下 phi=0 与 phi=pi/2 的比值
for ci = 1:numel(cfgs)
    name = cfgs{ci}{1};
    for rho = [1 2 3]
        i1 = strcmp(selrows(:,2),name) & strcmp(selrows(:,3),sprintf('%.2f',rho)) ...
             & abs(cellfun(@str2double, selrows(:,4))) < 1e-6 ...
             & abs(cellfun(@str2double, selrows(:,5)) - pi/3) < 1e-2;
        i2 = strcmp(selrows(:,2),name) & strcmp(selrows(:,3),sprintf('%.2f',rho)) ...
             & abs(cellfun(@str2double, selrows(:,4)) - pi/2) < 1e-2 ...
             & abs(cellfun(@str2double, selrows(:,5)) - pi/3) < 1e-2;
        if any(i1) && any(i2)
            r1 = str2double(selrows{find(i1,1),8}); r2 = str2double(selrows{find(i2,1),8});
            summ{end+1} = sprintf('anisotropy %-14s rho=%.1f ratio(phi=0)/ratio(phi=pi/2)=%.3f', ...
                name, rho, r1/max(r2,realmin));
        end
    end
end

%% ---------------- 4.2 single temperature cannot compensate ----------------
% 全局检验：融合层把 D_before 变成 D_after（折叠后二者由同一算子给出）。
% (i) 全体点上拟合一个常数 T；(ii) 分半径带检验——在近场拟合的 T 用到远场，
% 或反之。若选择性随半径变化，则单一 T 不能同时适用于两个半径带。
for d = [2 8]
    st = RandStream('mt19937ar', 'Seed', 4200 + d);
    Tgrid = logspace(log10(0.05), log10(20), 60);
    % ---- 全体点 ----
    X = sample_lorentz(d, 64, 2.0, st);
    [Ls, ~] = ilsr_build(ilsr_init_params(d, {'I','BR','RB'}, st, 0.8));
    Db = lorentz_dist(X);
    Da = lorentz_dist(norm_cols(ilsr_expand(X, Ls, ones(3,1)/3)));
    A = softmax_rows(-Da);
    [Tc, KLc, MDc] = fit_temperature_on(Db, A, Tgrid);
    temprows(end+1, :) = {'both', sprintf('d=%d all radii', d), 'constant T on D_before', ...
        sprintf('%.4f', Tc), sprintf('%.6f', KLc), sprintf('%.6f', MDc)}; %#ok<SAGROW>
    % ---- 分带 ----
    Xn = sample_lorentz(d, 48, 0.8, st);          % 近场 rho<=0.8
    rho_n = acosh(max(Xn(1,:), 1));
    Xf = sample_lorentz(d, 48, 1.0, st);          % 生成后用平移得到远场
    Xf = far_band(d, 3.0, 5.0, 48, st);
    Dnb = lorentz_dist(Xn); Dna = lorentz_dist(norm_cols(ilsr_expand(Xn, Ls, ones(3,1)/3)));
    Dfb = lorentz_dist(Xf); Dfa = lorentz_dist(norm_cols(ilsr_expand(Xf, Ls, ones(3,1)/3)));
    An = softmax_rows(-Dna); Af = softmax_rows(-Dfa);
    [Tn, ~, ~] = fit_temperature_on(Dnb, An, Tgrid);
    [Tf, ~, ~] = fit_temperature_on(Dfb, Af, Tgrid);
    KL_n2f = kl_rows(Af, softmax_rows(-Dfb / Tn));   % 近场温度用于远场
    KL_f2n = kl_rows(An, softmax_rows(-Dnb / Tf));   % 远场温度用于近场
    KL_n_self = kl_rows(An, softmax_rows(-Dnb / Tn));
    KL_f_self = kl_rows(Af, softmax_rows(-Dfb / Tf));
    temprows(end+1, :) = {'both', sprintf('d=%d near band', d), 'T*(near)', ...
        sprintf('%.4f', Tn), sprintf('%.6f', KL_n_self), '-'}; %#ok<SAGROW>
    temprows(end+1, :) = {'both', sprintf('d=%d far band', d), 'T*(far)', ...
        sprintf('%.4f', Tf), sprintf('%.6f', KL_f_self), '-'}; %#ok<SAGROW>
    temprows(end+1, :) = {'both', sprintf('d=%d cross', d), 'KL(far | T*(near))', ...
        '-', sprintf('%.6f', KL_n2f), '-'}; %#ok<SAGROW>
    temprows(end+1, :) = {'both', sprintf('d=%d cross', d), 'KL(near | T*(far))', ...
        '-', sprintf('%.6f', KL_f2n), '-'}; %#ok<SAGROW>
    summ{end+1} = sprintf(['temperature d=%d: global fit T*=%.3f KL=%.4f; ' ...
        'near T*=%.3f (self KL=%.4f), far T*=%.3f (self KL=%.4f); cross KL far<-near=%.4f, near<-far=%.4f'], ...
        d, Tc, KLc, Tn, KL_n_self, Tf, KL_f_self, KL_n2f, KL_f2n);
end
write_csv(fullfile(resdir, 'temperature_fit.csv'), {'scope','case','quantity','T','KL','maxdiff'}, temprows);

%% ---------------- 4.3 Poincare disk figure ----------------
figure('Position', [100 100 900 420], 'Color', 'w');
d2 = 2;
st = RandStream('mt19937ar', 'Seed', 4301);
Lb = lorentz_boost([1.2; 0]);
for sp = 1:2
    subplot(1, 2, sp);
    hold on; axis equal off;
    % 极坐标网格：半径 0.2..3.4，角度 0..2pi
    for rr = [0.2 0.5 1 1.5 2 2.6 3.4]
        ph = linspace(0, 2*pi, 80);
        Xg = [cosh(rr)*ones(1, numel(ph)); sinh(rr)*cos(ph); sinh(rr)*sin(ph)];
        if sp == 2; Xg = Lb * Xg; end
        pk = poincare_coords(Xg);
        plot(pk(1,:), pk(2,:), '-', 'Color', [0.6 0.6 0.6]);
    end
    for ph = linspace(0, 2*pi, 13)
        rr = linspace(0, 3.4, 60);
        Xg = [cosh(rr); sinh(rr)*cos(ph); sinh(rr)*sin(ph)];
        if sp == 2; Xg = Lb * Xg; end
        pk = poincare_coords(Xg);
        plot(pk(1,:), pk(2,:), '-', 'Color', [0.6 0.6 0.6]);
    end
    % 一条主测地线（boost 方向）
    Xg = [cosh(linspace(-2.5,2.5,120)); sinh(linspace(-2.5,2.5,120)); zeros(1,120)];
    if sp == 2; Xg = Lb * Xg; end
    pk = poincare_coords(Xg);
    plot(pk(1,:), pk(2,:), '-', 'Color', [0.1 0.3 0.8], 'LineWidth', 1.6);
    th = linspace(0, 2*pi, 200);
    plot(cos(th), sin(th), 'k-', 'LineWidth', 0.8);
    p0 = poincare_coords([1; 0; 0]);
    if sp == 1
        plot(0, 0, 'k.', 'MarkerSize', 14);
        title('before: polar grid on H^2 (origin)');
    else
        q = poincare_coords(Lb * [1; 0; 0]);
        plot(q(1), q(2), 'r.', 'MarkerSize', 16);
        title(sprintf('after one boost (b=1.2): origin -> |p|=%.3f', norm(q)));
    end
    xlim([-1.05 1.05]); ylim([-1.05 1.05]);
end
exportgraphics(gcf, fullfile(resdir, 's4_poincare.png'), 'Resolution', 160);
close(gcf);

% 数值校验：boost 后，原点的 rho-圆应变成以 q=B*O 为心的测地圆（距离全为 rho）
qpt = Lb * [1; 0; 0];
chk = 0;
for rr = [0.5 1.5 2.5]
    ph = linspace(0, 2*pi, 40);
    Xg = [cosh(rr)*ones(1, numel(ph)); sinh(rr)*cos(ph); sinh(rr)*sin(ph)];
    Yg = Lb * Xg;
    dd = lorentz_dist([Yg, qpt]);
    chk = max(chk, max(abs(dd(1:end-1, end) - rr)));
end
summ{end+1} = sprintf('poincare check: max |d(mapped grid point, mapped origin) - rho| = %.3e', chk);

%% ---------------- 4.4 positive control: rank-1 projection ----------------
% L=diag(1,0,...) 把一切压到时间轴：双曲距离→0。
Lp = diag([1; zeros(d2, 1)]);
rho = [0.05 0.2 0.5 1 2 3 4 5];
for i = 1:numel(rho)
    th = pi/3;
    x = [cosh(rho(i)); sinh(rho(i))*[cos(th/2); sin(th/2)]];
    y = [cosh(rho(i)); sinh(rho(i))*[cos(-th/2); sin(-th/2)]];
    X = [x y];
    Y = norm_cols(Lp * X);
    DX = lorentz_dist(X); DY = lorentz_dist(Y);
    h = DY(1, 2) / DX(1, 2);
    e = norm(Lp*x - Lp*y) / norm(x - y);
    selrows(end+1, :) = {'d=2', 'rank1 diag(1,0,0)', sprintf('%.2f', rho(i)), '0.00', ...
        sprintf('%.2f', th), sprintf('%.6e', DX(1,2)), ...
        sprintf('%.6e', DY(1,2)), sprintf('%.6e', h)}; %#ok<SAGROW>
    if abs(rho(i) - 2) < 1e-9
        summ{end+1} = sprintf('positive control rank1 rho=2: hyperbolic ratio=%.3e, ambient Euclidean ratio=%.3e (both collapse; no bug)', h, e);
    end
end

% 对照：Lorentz boost 是双曲等距（h≡1），但不是欧氏等距
rho = 2;
x = [cosh(rho); sinh(rho)*[cos(0); sin(0)]];
y = [cosh(rho); sinh(rho)*[cos(pi/3); sin(pi/3)]];
X = [x y];
Y = Lb * X;
DX = lorentz_dist(X); DY = lorentz_dist(Y);
h = DY(1, 2) / DX(1, 2);
e = norm(Lb*x - Lb*y) / norm(x - y);
summ{end+1} = sprintf('isometry control rho=2, angles 0 vs pi/3: hyperbolic ratio=%.15f, ambient Euclidean ratio=%.4f', h, e);
% 随机点对上的欧氏失真
eall = zeros(1, 200);
for k = 1:200
    z1 = randn(2, 1); z1 = z1 / norm(z1);
    z2 = randn(2, 1); z2 = z2 / norm(z2);
    r1 = 0.2 + 2.8*rand; r2 = 0.2 + 2.8*rand;
    p1 = [cosh(r1); sinh(r1)*z1]; p2 = [cosh(r2); sinh(r2)*z2];
    eall(k) = norm(Lb*p1 - Lb*p2) / norm(p1 - p2);
end
summ{end+1} = sprintf('isometry control: Euclidean distortion over 200 random pairs: mean|e-1|=%.4f, max|e-1|=%.4f', ...
    mean(abs(eall - 1)), max(abs(eall - 1)));

%% ---------------- figures: contraction + attention heatmaps ----------------
figure('Position', [100 100 1100 380], 'Color', 'w');
subplot(1,3,1); hold on; grid on;
names = {'I','boost(b=1.0)','composite3'};
cols = lines(numel(names));
for ci = 1:numel(names)
    idx = strcmp(selrows(:,2), names{ci}) & strcmp(selrows(:,4), '0.00') ...
          & abs(cellfun(@str2double, selrows(:,5)) - pi/3) < 1e-2;
    rr = cellfun(@str2double, selrows(idx, 3));
    vv = cellfun(@str2double, selrows(idx, 8));
    [rr, o] = sort(rr); vv = vv(o);
    plot(rr, vv, '-o', 'Color', cols(ci,:), 'MarkerSize', 4);
end
xlabel('\rho (geodesic radius)'); ylabel('d(Lx,Ly)/d(x,y)');
title('contraction vs radius (\theta=\pi/3, \phi=0)'); legend(names, 'Location','best');

subplot(1,3,2); hold on; grid on;
d = 2;
st = RandStream('mt19937ar', 'Seed', 4202);
X = sample_lorentz(d, 48, 2.0, st);
[Ls, ~] = ilsr_build(ilsr_init_params(d, {'I','BR','RB'}, st, 0.8));
Yl = norm_cols(ilsr_expand(X, Ls, ones(3,1)/3));
Dl = lorentz_dist(Yl);
imagesc(softmax_rows(-Dl)); colorbar; axis square;
title('A_{ILSR} (folded distances)');

subplot(1,3,3);
% 用最优 T 重新画
Tgrid = logspace(log10(0.05), log10(20), 60);
A_l = softmax_rows(-Dl);
[Tl, ~, ~] = fit_temperature_on(Dl, A_l, Tgrid);
imagesc(softmax_rows(-Dl/Tl)); colorbar; axis square;
title(sprintf('best single-T softmax (T*=%.3f)', Tl));
exportgraphics(gcf, fullfile(resdir, 's4_selectivity.png'), 'Resolution', 160);
close(gcf);

%% ---------------- summary file ----------------
fid = fopen(fullfile(resdir, 's4_summary.txt'), 'w');
fprintf(fid, 'S4 selectivity and single-temperature compensation\n');
fprintf(fid, 'Contraction ratio s = d(Lx,Ly)/d(x,y) at equal radius rho, angular gap theta=pi/3.\n\n');
for i = 1:numel(summ)
    fprintf(fid, '%s\n', summ{i});
end
fclose(fid);
fprintf('S4 done: %d rows selectivity, %d rows temperature\n', size(selrows,1), size(temprows,1));

%% ---------------- local functions ----------------
function Y = norm_cols(S)
q = -sum(S .* (lorentz_J(size(S,1)) * S), 1);
r = sqrt(max(q, 0));
Y = S ./ r;
Y(:, ~(q > 0)) = NaN;
end

function A = softmax_rows(Z)
Z = Z - max(Z, [], 2);
E = exp(Z);
A = E ./ sum(E, 2);
end

function D2 = square_dist(X)
m = size(X, 2);
D2 = zeros(m, m);
for i = 1:m
    D2(i, :) = sum((X - X(:, i)).^2, 1);
end
end

function [Tbest, KLbest, MDbest] = fit_temperature_on(D, A, Tgrid)
Tbest = 1; KLbest = inf; MDbest = inf;
for T = Tgrid
    AT = softmax_rows(-D / T);
    kl = kl_rows(A, AT);
    if kl < KLbest
        KLbest = kl; Tbest = T; MDbest = max_abs(A, AT);
    end
end
end

function [p, KLbest, MDbest] = fit_power_temperature(D, A)
% 距离相关温度：g(d) = a*d^b  =>  softmax(-a*d^b)
pgrid = [0.5 0.75 1.0 1.25 1.5 2.0 2.5 3.0];
Tgrid = logspace(log10(0.05), log10(20), 40);
p = [1 1]; KLbest = inf; MDbest = inf;
for b = pgrid
    Db = D.^b;
    for a = Tgrid
        AT = softmax_rows(-a * Db);
        kl = kl_rows(A, AT);
        if kl < KLbest
            KLbest = kl; p = [a b]; MDbest = max_abs(A, AT);
        end
    end
end
end

function X = far_band(d, rmin, rmax, N, st)
% 在半径 [rmin, rmax] 内均匀取点（方向均匀）
X = zeros(d+1, N);
for i = 1:N
    z = randn(st, d, 1); z = z / norm(z);
    rho = rmin + (rmax - rmin) * rand(st, 1);
    X(:, i) = [cosh(rho); sinh(rho)*z];
end
end

function v = kl_rows(P, Q)
P = max(P, realmin); Q = max(Q, realmin);
v = mean(sum(P .* (log(P) - log(Q)), 2));
end

function v = max_abs(a, b)
d = abs(a - b); d(~isfinite(d)) = 0;
v = max(d(:));
end

function pk = poincare_coords(X)
% X: (d+1) x N Lorentz 点 → Poincaré 球坐标 (d x N)
r = acosh(max(X(1, :), 1));
sp = sqrt(max(sum(X(2:end, :).^2, 1), realmin));
u = X(2:end, :) ./ sp;
pk = tanh(r / 2) .* u;
end
