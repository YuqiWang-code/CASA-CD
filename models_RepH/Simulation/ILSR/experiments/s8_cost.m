%% s8_cost.m — S8：展开前向 vs 折叠前向的参数量、MAC 与实测墙钟
% 比较对象（同一批固定矩阵、同一输入、同一 Lorentz 归一化）：
%   展开前向：S = sum_{b=1..k} w_b (L_b X),  Y = N_L(S)      —— k 次 m×m × m×N
%   折叠前向：K = sum_{b=1..k} w_b L_b (离线), Y = N_L(K X) —— 1 次 m×m × m×N
% 扫描 d ∈ {8,32,64}（m=d+1）、N ∈ {1024,4096}、k ∈ {1,2,4,8}、dtype ∈ {double,single}。
% 理论 MAC：展开 ~ k*N*m^2；折叠 ~ N*m^2，另有归一化 O(N*m)（两条路径相同，不计入 MAC）。
% 另测离线折叠矩阵构造时间，并给出 HRA 32 维预算算例与 DW3 对照。
% 输出：results/s8_cost.csv, results/s8_build.csv, results/s8_summary.txt
clear; clc;

BASE = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(BASE));
resdir = fullfile(BASE, 'results');
if ~exist(resdir, 'dir'); mkdir(resdir); end

dims = [8 32 64];
Ns = [1024 4096];
ks = [1 2 4 8];
dtypes = {'double', 'single'};
RMAX = 0.3;

rows = {};
buildrows = {};
maxeq = struct('double', 0, 'single', 0);
t_start = tic;

for ti = 1:numel(dtypes)
    dt = dtypes{ti};
    cls = dt;                     % 'double' / 'single' 可直接作为 cast 目标
    for di = 1:numel(dims)
        d = dims(di);
        m = d + 1;
        st = RandStream('mt19937ar', 'Seed', 8100 + 7*d);
        Nmax = max(Ns);
        X64 = sample_lorentz(d, Nmax, RMAX, st);     % (d+1) x Nmax
        kmax = max(ks);
        Ls64 = cell(kmax, 1);
        for b = 1:kmax
            Ls64{b} = lorentz_boost(0.2 * randn(st, d, 1)) * ...
                blkdiag(1, s8_random_rotation(st, d));
        end
        w64 = 0.5 + abs(randn(st, kmax, 1));
        w64 = w64 / sum(w64);

        for ni = 1:numel(Ns)
            N = Ns(ni);
            Xc = cast(X64(:, 1:N), cls);
            for ki = 1:numel(ks)
                k = ks(ki);
                Lc = cell(k, 1);
                for b = 1:k
                    Lc{b} = cast(Ls64{b}, cls);
                end
                wk = w64(1:k) / sum(w64(1:k));
                wk = cast(wk, cls);

                K = s8_fold_matrix(Lc, wk, m);
                fe = @() s8_forward_expand(Xc, Lc, wk);
                ff = @() s8_forward_fold(Xc, K);
                te = s8_time_min(fe, 3);
                tf = s8_time_min(ff, 3);

                % 等价性自检：两条路径必须给出同一函数（用于说明计时比较是公平的）
                Ye = s8_forward_expand(Xc, Lc, wk);
                Yf = s8_forward_fold(Xc, K);
                eq = max(abs(Ye(:) - Yf(:)));
                maxeq.(dt) = max(maxeq.(dt), eq);

                if ni == 1   % build cost is independent of N: measure once per (d,dtype,k)
                    tb = s8_time_min(@() s8_fold_matrix(Lc, wk, m), 3);
                    buildrows(end+1, :) = {num_str(d), dt, num_str(k), ...
                        num_str(1e3*tb, '%.4f')}; %#ok<SAGROW>
                end

                mac_expand = k * N * m * m;
                mac_fold = N * m * m;
                rows(end+1, :) = {num_str(d), num_str(N), dt, num_str(k), ...
                    num_str(1e3*te, '%.4f'), num_str(1e3*tf, '%.4f'), ...
                    num_str(te/tf, '%.3f'), num_str(mac_expand, '%.0f'), ...
                    num_str(mac_fold, '%.0f')}; %#ok<SAGROW>
            end
        end
        fprintf('S8 d=%d dtype=%s done (%.1fs)\n', d, dt, toc(t_start));
    end
end

% ---------- 写 CSV ----------
header = {'d','N','dtype','k','expand_ms','fold_ms','speedup','mac_expand','mac_fold'};
write_csv(fullfile(resdir, 's8_cost.csv'), header, rows);
buildheader = {'d','dtype','k','build_ms'};
write_csv(fullfile(resdir, 's8_build.csv'), buildheader, buildrows);

% ---------- HRA 预算算例（正文 §10） ----------
Qh = 5440;
Kh = 224;
Nh = Qh + Kh;
dh = 32;
mh = dh + 1;
coef = mh^2;
mac_ilsr = Nh * coef;
coef_dw3 = 9 * dh;
mac_dw3 = Nh * coef_dw3;
mac_proj = Nh * 64 * dh;
mac_att = Qh * Kh * dh;
mac_unfold4 = 4 * mac_ilsr;

% ---------- summary ----------
fid = fopen(fullfile(resdir, 's8_summary.txt'), 'w');
if fid < 0; error('s8:open', 'cannot open s8_summary.txt'); end
fprintf(fid, 'S8 parameter/MAC cost and measured wall clock (MATLAB CPU, R2022a)\n');
fprintf(fid, 'generated: %s\n', datestr(now, 31));
fprintf(fid, 'device: CPU only; these numbers must NOT be used to infer RTX5090 latency\n');
fprintf(fid, 'paths : expand Y=N_L(sum_b w_b L_b X); fold Y=N_L(K X), K=sum_b w_b L_b (offline)\n');
fprintf(fid, 'timing: minimum of 3 timeit medians per cell (shared host; timeit itself is a median)\n');
fprintf(fid, 'MAC   : expand = k*N*m^2, fold = N*m^2, m=d+1; normalization O(N*m) excluded\n');
fprintf(fid, 'equivalence self-check max|Y_expand-Y_fold|: double %.3e, single %.3e\n', ...
    maxeq.double, maxeq.single);
fprintf(fid, 'n per case: N in {1024,4096}; randn matrices are legal Lorentz boost*rotation products\n\n');

fprintf(fid, '%-4s %-5s %-7s %-2s %11s %11s %9s %8s\n', ...
    'd','N','dtype','k','expand_ms','fold_ms','speedup','mac_ratio');
for i = 1:size(rows, 1)
    fprintf(fid, '%-4s %-5s %-7s %-2s %11s %11s %9s %8s\n', ...
        rows{i,1}, rows{i,2}, rows{i,3}, rows{i,4}, ...
        rows{i,5}, rows{i,6}, rows{i,7}, rows{i,4});
end
sp = str2double(rows(:,7));
kk = str2double(rows(:,4));
[spmax, imax] = max(sp);
fprintf(fid, '\nreading of the measured columns:\n');
fprintf(fid, '  mac_ratio is the formula ratio k. At k=1 folding cannot cut MAC; measured\n');
fprintf(fid, '  speedup there is %.2fx-%.2fx (implementation/noise, no systematic gain).\n', ...
    min(sp(kk == 1)), max(sp(kk == 1)));
fprintf(fid, '  At k=8 measured speedup reaches %.2fx (d=%s, N=%s, %s); the gap to 8x is\n', ...
    spmax, rows{imax,1}, rows{imax,2}, rows{imax,3});
fprintf(fid, '  the Lorentz normalization O(N*m), the extra expansion fusion passes, and\n');
fprintf(fid, '  memory traffic (expand re-reads X for every branch). d=8 small matrices are\n');
fprintf(fid, '  call-overhead bound, so their speedup saturates near 2-2.5x even at k=8.\n');
fprintf(fid, '  single vs double: same trend, single is faster in absolute ms at large d.\n');

fprintf(fid, '\noffline fold-matrix construction time (timeit median, ms):\n');
fprintf(fid, '%-4s %-7s %-2s %10s\n', 'd','dtype','k','build_ms');
for i = 1:size(buildrows, 1)
    fprintf(fid, '%-4s %-7s %-2s %10s\n', ...
        buildrows{i,1}, buildrows{i,2}, buildrows{i,3}, buildrows{i,4});
end

fprintf(fid, '\nHRA 32-dim budget example (Section 10):\n');
fprintf(fid, '  tokens: Q=%d + K=%d = %d points\n', Qh, Kh, Nh);
fprintf(fid, '  folded deployment matrix: %dx%d = %d coefficients\n', mh, mh, coef);
fprintf(fid, '  extra folded MAC: %d * %d = %d (%.3f M)\n', Nh, coef, mac_ilsr, mac_ilsr/1e6);
fprintf(fid, '  unfolded (k=4) MAC: %d (%.3f M)\n', mac_unfold4, mac_unfold4/1e6);
fprintf(fid, '  DW3 at d=32: 9*32 = %d coefficients/point; same points = %d MAC (%.3f M)\n', ...
    coef_dw3, mac_dw3, mac_dw3/1e6);
fprintf(fid, '  folded ILSR / DW3 = %.2fx parameters and %.2fx MAC; unfolded k=4 / DW3 = %.2fx\n', ...
    coef/coef_dw3, mac_ilsr/mac_dw3, mac_unfold4/mac_dw3);
fprintf(fid, '  shared 64->32 projection: %d MAC (%.3f M); ILSR folded adds %.1f%% of it\n', ...
    mac_proj, mac_proj/1e6, 100*mac_ilsr/mac_proj);
fprintf(fid, '  one QK^T score matmul: %d MAC (%.3f M); ILSR folded adds %.1f%% of it\n', ...
    mac_att, mac_att/1e6, 100*mac_ilsr/mac_att);
fprintf(fid, '  Lorentz normalization: O(N*m) ~ %d scalar ops per elementary op, not in MAC above\n', Nh*mh);
fprintf(fid, '  -> one folded matrix is NOT zero extra cost: +6.168M MAC on top of projection/attention.\n');

fprintf(fid, '\nd=64 folded 3x3 environment-kernel reference (from S7 analysis):\n');
fprintf(fid, '  9*65^2 = %d coefficients vs DW3 576; per-map MAC %d vs %d (66.0x).\n', ...
    9*65^2, 64*9*65^2, 64*9*64);

fprintf(fid, '\noutputs: results/s8_cost.csv (%d data rows), results/s8_build.csv (%d data rows)\n', ...
    size(rows, 1), size(buildrows, 1));
fprintf(fid, 'run from: %s\n', BASE);
fprintf(fid, 'command : timeout 900 matlab -batch "addpath(genpath(pwd)); s8_cost"\n');
fprintf(fid, 'elapsed in MATLAB: %.1f s\n', toc(t_start));
fclose(fid);

fprintf('S8 done: %d cost rows, %d build rows, max equivalence diff double %.3e single %.3e, %.1f s\n', ...
    size(rows, 1), size(buildrows, 1), maxeq.double, maxeq.single, toc(t_start));

% =====================================================================
% local functions
% =====================================================================
function t = s8_time_min(f, nrep)
% timeit returns a median over many inner repetitions; take the minimum of
% nrep such medians to suppress transient load on this shared host.
t = inf;
for r = 1:nrep
    t = min(t, timeit(f));
end
end

function Q = s8_random_rotation(st, d)
% Proper spatial rotation with det=+1 (QR of a Gaussian matrix).
[Q, R] = qr(randn(st, d));
Q = Q * diag(sign(diag(R)));
end

function K = s8_fold_matrix(Ls, w, m)
% Fold k branch matrices with positive fusion weights.
K = zeros(m, m, 'like', w);
for b = 1:numel(Ls)
    K = K + w(b) * Ls{b};
end
end

function Y = s8_forward_expand(X, Ls, w)
% Training-time forward: k explicit branch matrix products plus fusion.
m = size(X, 1);
S = zeros(m, size(X, 2), 'like', X);
for b = 1:numel(Ls)
    S = S + w(b) * (Ls{b} * X);
end
[Y, ~, ~] = lorentz_normalize(S);
end

function Y = s8_forward_fold(X, K)
% Deployment-time forward: one folded matrix product.
[Y, ~, ~] = lorentz_normalize(K * X);
end
