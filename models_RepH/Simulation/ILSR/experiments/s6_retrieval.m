%% s6_retrieval.m — S6：HRA 式 Q/K 检索协议下的弱变化与伪变化
% 数据与 S5 独立：场景级生成，Q/K 由“场景锚 + 视点偏移 + 干扰 + 噪声”构成，
% y in {0,1} 独立决定真实变化；伪变化 = y=0 但干扰位移与真实变化同量级。
%   A_ij = softmax_j( -d_L^2(F(Q_i), F(K_j)) / (2 tau^2) )
% 表示族：H-id / H-iso（随机等距）/ H-ilsr（随机 ILSR-4 折叠）/ E-lin（欧氏正交）
% 输出 results/s6_retrieval.csv, s6_summary.txt, s6_auc.png
clear; clc;

BASE = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(BASE));
resdir = fullfile(BASE, 'results');
if ~exist(resdir, 'dir'); mkdir(resdir); end

D = 8; M = D + 1;
R = 5;  NQ = 4;
NOISES = [0.20 0.35 0.70];
DELTA = struct('strong', 0.90, 'weak', 0.25);
NC = struct('val', 40, 'test', 60);
GEN_SEEDS = 8001:8005;
arms = {'H-id','H-iso','H-ilsr','E-lin'};
HDR = {'gen_seed','split','arm','noise','delta','tau','auc_global','auc_scene', ...
       'top1_acc','weak_recall','pseudo_fa','entropy','p_true'};
csvfile = fullfile(resdir, 's6_retrieval.csv');
rows = {};
BOOT = struct();    % per-scene weak recall, test, noise 0.20

for gs = GEN_SEEDS
    % ---------- 先生成数据（固定，供所有 arm 共用） ----------
    st = RandStream('mt19937ar', 'Seed', gs);
    DATA = struct();
    for nz = NOISES
        for dn = {'strong','weak'}
            for sp = {'val','test'}
                key = sprintf('%s_%s_%s', sp{1}, dn{1}, strrep(num2str(nz),'.','p'));
                DATA.(key) = gen_split(D, M, R, NC.(sp{1}), NQ, nz, DELTA.(dn{1}), st);
            end
        end
    end
    for ai = 1:numel(arms)
        [fmap, is_euclid] = make_arm(arms{ai}, D, M, RandStream('mt19937ar','Seed', gs + 100*ai));
        for nz = NOISES
            for dn = {'strong','weak'}
                for sp = {'val','test'}
                    key = sprintf('%s_%s_%s', sp{1}, dn{1}, strrep(num2str(nz),'.','p'));
                    ds = DATA.(key);
                    FQ = apply_map(fmap, ds.Q, is_euclid);
                    FK = apply_map(fmap, ds.K, is_euclid);
                    d2 = pair_dist(FQ, FK, is_euclid);
                    % tau：仅用 val 上的真实组 NLL 选择
                    if strcmp(sp{1}, 'val')
                        tau = 1.0; best = inf;
                        for cand = [0.25 0.5 0.75 1 1.5 2 3 4]
                            P = softmax_rows(-d2 / (2*cand^2));
                            nll = mean(-log(max(sum(P .* (ds.grpK == ds.grpQ), 2), 1e-12)));
                            if nll < best; best = nll; tau = cand; end
                        end
                        TAU.(strrep(arms{ai},'-','_')).(dn{1}).(['n' strrep(num2str(nz),'.','p')]) = tau; %#ok<SAGROW>
                    else
                        tau = TAU.(strrep(arms{ai},'-','_')).(dn{1}).(['n' strrep(num2str(nz),'.','p')]);
                    end
                    P = softmax_rows(-d2 / (2*tau^2));
                    met = metrics(P, ds, D);
                    rows(end+1, :) = {sprintf('%d', gs), sp{1}, arms{ai}, ...
                        sprintf('%.2f', nz), dn{1}, sprintf('%.4f', tau), ...
                        sprintf('%.6f', met.auc_global), sprintf('%.6f', met.auc_scene), ...
                        sprintf('%.6f', met.acc), sprintf('%.6f', met.weak_rec), ...
                        sprintf('%.6f', met.pseudo_fa), sprintf('%.6f', met.entropy), ...
                        sprintf('%.6f', met.p_true)}; %#ok<SAGROW>
                    write_csv(csvfile, HDR, rows);
                    if strcmp(sp{1},'test') && strcmp(dn{1},'weak') && abs(nz-0.20) < 1e-9
                        BOOT.(strrep(arms{ai},'-','_')) = met.rec_by_scene;
                    end
                end
            end
        end
    end
end

% ---------------- 汇总 ----------------
fid = fopen(fullfile(resdir, 's6_summary.txt'), 'w');
fprintf(fid, 'S6 retrieval: %d generation seeds x 3 noises x 2 change strengths; test scenes=%d\n', ...
    numel(GEN_SEEDS), NC.test);
fprintf(fid, 'tau fitted on val only; test never used for selection. Mean over seeds (macro over scenes).\n\n');
fprintf(fid, '%-8s %-6s %-7s %-10s %-10s %-9s %-9s %-9s %-8s\n', ...
    'arm','noise','delta','auc_global','auc_scene','top1_acc','weak_rec','pseudo_fa','entropy');
for ai = 1:numel(arms)
    for nz = NOISES
        for dn = {'strong','weak'}
            sel = strcmp(rows(:,2),'test') & strcmp(rows(:,3),arms{ai}) & ...
                  strcmp(rows(:,4),sprintf('%.2f',nz)) & strcmp(rows(:,5),dn{1});
            if ~any(sel); continue; end
            v = cellfun(@str2double, rows(sel, 7:12));
            fprintf(fid, '%-8s %-6.2f %-7s %-10.4f %-10.4f %-9.4f %-9.4f %-9.4f %-8.4f\n', ...
                arms{ai}, nz, dn{1}, mean(v));
        end
    end
end
fprintf(fid, '\nPaired deltas (mean over seeds, test, noise=0.20):\n');
for dn = {'strong','weak'}
    fprintf(fid, '  delta=%-6s  ', dn{1});
    for ai = 1:numel(arms)
        sel = strcmp(rows(:,2),'test') & strcmp(rows(:,3),arms{ai}) & ...
              strcmp(rows(:,4),'0.20') & strcmp(rows(:,5),dn{1});
        fprintf(fid, '%s=%.4f/%.4f  ', arms{ai}, ...
            mean(cellfun(@str2double, rows(sel,8))), mean(cellfun(@str2double, rows(sel,10))));
    end
    fprintf(fid, '\n');
end
fprintf(fid, '\nbootstrap 95%% CI by scene (weak change, noise 0.20, test):\n');
for ai = 1:numel(arms)
    nm = strrep(arms{ai},'-','_');
    if isfield(BOOT, nm)
        v = BOOT.(nm);
        [lo, hi] = boot_ci(v);
        fprintf(fid, '  %-8s weak_recall mean=%.4f CI=[%.4f, %.4f]\n', arms{ai}, mean(v), lo, hi);
    end
end
fclose(fid);

% ---------------- 图 ----------------
figure('Position',[100 100 760 380],'Color','w'); hold on; grid on;
cols = lines(numel(arms));
for ai = 1:numel(arms)
    ys = zeros(1, numel(NOISES));
    for k = 1:numel(NOISES)
        sel = strcmp(rows(:,2),'test') & strcmp(rows(:,3),arms{ai}) & ...
              strcmp(rows(:,4),sprintf('%.2f',NOISES(k))) & strcmp(rows(:,5),'weak');
        ys(k) = mean(cellfun(@str2double, rows(sel, 8)));
    end
    plot(NOISES, ys, '-o', 'Color', cols(ai,:), 'LineWidth', 1.4);
end
xlabel('noise level'); ylabel('scene-level AUC (weak change)');
legend(arms, 'Location','southwest'); title('S6: weak-change retrieval vs noise (test)');
exportgraphics(gcf, fullfile(resdir,'s6_auc.png'), 'Resolution', 150); close(gcf);
fprintf('S6 done: %d rows\n', size(rows,1));

%% ================= helpers =================
function [fmap, is_euclid] = make_arm(name, d, m, st)
is_euclid = false;
switch name
    case 'H-id'
        fmap = eye(m);
    case 'H-iso'
        Rm = lorentz_rotation(rotation_givens(0.8*randn(st, d*(d-1)/2, 1)));
        Bm = lorentz_boost(0.8*randn(st, d, 1));
        fmap = Bm * Rm;
    case 'H-ilsr'
        Rm = lorentz_rotation(rotation_givens(0.8*randn(st, d*(d-1)/2, 1)));
        Bm = lorentz_boost(0.8*randn(st, d, 1));
        fmap = 0.4*eye(m) + 0.2*Rm + 0.2*Bm + 0.2*(Bm*Rm);
    case 'E-lin'
        A = randn(st, d, d);
        [U, ~, V] = svd(A);
        fmap = U * V';
        is_euclid = true;
end
end

function Y = apply_map(fmap, X, is_euclid)
if is_euclid
    Y = fmap * X(2:end, :);
else
    Y = lorentz_normalize(fmap * X);
end
end

function d2 = pair_dist(FQ, FK, is_euclid)
if is_euclid
    d2 = zeros(size(FQ,2), size(FK,2));
    for i = 1:size(FQ,2)
        dd = FQ(:,i) - FK;
        d2(i,:) = sum(dd.^2, 1);
    end
else
    d2 = lorentz_dist2(FQ, FK);
end
end

function P = softmax_rows(Z)
Z = Z - max(Z, [], 2);
E = exp(Z);
P = E ./ sum(E, 2);
end

function met = metrics(P, ds, D)
grpQ = ds.grpQ; grpK = ds.grpK; nstQ = ds.nstateQ;
pos = (grpK == grpQ);                 % NQ x NK logical
met.auc_global = auc_score(P(:), pos(:));
[~, kmax] = max(P, [], 2);
lin = sub2ind(size(P), (1:numel(kmax))', kmax);
met.acc  = mean(pos(lin));
nstK = ds.nstateK;
% 伪变化误检：y=0 的 query 把“同场景的 changed 原型”排到第一（而不是任意场景）
is_null = (nstQ == 0);
fa = false(sum(is_null), 1);
nullrows = find(is_null);
for t = 1:numel(nullrows)
    fa(t) = (grpK(kmax(nullrows(t))) == grpQ(nullrows(t))) && (nstK(kmax(nullrows(t))) == 1);
end
met.pseudo_fa = mean(fa);
met.chance_top1 = 1 / (2*5);
met.chance_fa = 1 / (2*5);
met.weak_rec = mean(pos(lin(nstQ == 1)));
met.entropy = mean(-sum(P .* log(max(P, 1e-12)), 2));
met.p_true = mean(sum(P .* pos, 2));
% per-scene weak recall (rows with y=1)
us = unique(ds.sceneQ);
rec = zeros(numel(us),1);
for u = 1:numel(us)
    rowsq = find(ds.sceneQ == us(u) & nstQ == 1);
    if isempty(rowsq); rec(u) = NaN; continue; end
    ok = false(numel(rowsq),1);
    for t = 1:numel(rowsq)
        ok(t) = pos(rowsq(t), kmax(rowsq(t)));
    end
    rec(u) = mean(ok);
end
met.rec_by_scene = rec(~isnan(rec));
% scene-level AUC: mean over scenes of the per-scene pair AUC
aucs = zeros(numel(us),1);
for u = 1:numel(us)
    s = (ds.sceneQ == us(u));
    aucs(u) = auc_score(P(s,:), pos(s,:));
end
met.auc_scene = mean(aucs);
end

function [lo, hi] = boot_ci(v)
st = RandStream('mt19937ar','Seed', 99);
bs = zeros(1000,1);
for b = 1:1000
    idx = randi(st, numel(v), numel(v), 1);
    bs(b) = mean(v(idx));
end
bs = sort(bs);
lo = bs(max(1, round(0.025*numel(bs))));
hi = bs(min(numel(bs), round(0.975*numel(bs))));
end

function ds = gen_split(d, m, R, nscene, nq, noise, delta, st)
% 场景：h 为切空间锚（半径 1.2），u 为单位变化方向，a1/a2 为干扰。
K = zeros(m, nscene * 2 * R);
Q = zeros(m, nscene * nq);
grpK = zeros(1, nscene*2*R); nstateK = zeros(1, nscene*2*R);
grpQ = zeros(nscene*nq, 1); nstateQ = zeros(nscene*nq, 1);
sceneQ = zeros(nscene*nq, 1);
ck = 0; cq = 0;
for s = 1:nscene
    h = randn(st, d, 1); h = 1.2 * h / norm(h);
    u = randn(st, d, 1); u = u / norm(u);
    for state = 0:1
        for r = 1:R
            c = 0.35 * randn(st, d, 1);
            a = noise * randn(st, d, 1);
            v = h + c + state*delta*u + a;
            ck = ck + 1;
            K(:, ck) = lift_tan(v);
            grpK(ck) = s; nstateK(ck) = state;
        end
    end
    for q = 1:nq
        y = mod(q-1, 2);                       % 交替 0/1
        r = mod(q-1, R) + 1;
        c = 0.35 * randn(st, d, 1);
        a = noise * randn(st, d, 1);
        pseudo = 0;
        if y == 0 && mod(q, 2) == 0
            pseudo = 1.6 * noise * (randn(st, d, 1) / norm(randn(st, 1)));
        end
        v = h + c + y*delta*u + a + pseudo;
        cq = cq + 1;
        Q(:, cq) = lift_tan(v);
        grpQ(cq) = s; nstateQ(cq) = y; sceneQ(cq) = s;
    end
end
ds = struct('Q', Q, 'K', K, 'grpQ', grpQ, 'grpK', grpK, ...
            'nstateQ', nstateQ, 'nstateK', nstateK, 'sceneQ', sceneQ);
end

function x = lift_tan(v)
% 原点指数映射：tangent v -> [sqrt(1+|v|^2); v]
x = [sqrt(1 + sum(v.^2, 1)); v];
end
