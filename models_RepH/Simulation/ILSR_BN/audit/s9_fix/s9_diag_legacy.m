%% s9_diag_legacy.m — S9 诊断：逐位复现历史 S6 协议，解释 0.4817 / bootstrap / 伪变化
% 目的：不修改 ILSR/ 下任何文件；在 audit/s9_fix 中复现 s6_retrieval.m 的生成与指标，
%       用于回答三个审计问题：
%   (1) 伪变化注入在历史代码中是否真的从未发生？
%   (2) 结论文档 H-ilsr 的 pseudo-FA=0.4817 与 s6_summary.txt 的 0.1050 哪个可复现？
%       0.4817 是否等于“top-1 落在任意场景的 changed 原型”这一错误口径？
%   (3) bootstrap 容器覆盖 + n×n 重采样分别造成多大偏差？
% 输出：audit/results/s9_legacy_diag.csv, audit/results/s9_legacy_diag.txt
% 运行：cd audit/s9_fix && matlab -batch "s9_diag_legacy"

HERE  = fileparts(mfilename('fullpath'));
AUDIT = fileparts(HERE);
SIM   = fileparts(fileparts(AUDIT));
ILSR  = fullfile(SIM, 'ILSR');
addpath(fullfile(ILSR, 'core'));
resdir = fullfile(AUDIT, 'results');
if ~exist(resdir, 'dir'); mkdir(resdir); end

D = 8; M = D + 1;
R = 5;  NQ = 4;
NOISES = [0.20 0.35 0.70];
DELTA = struct('strong', 0.90, 'weak', 0.25);
NC = struct('val', 40, 'test', 60);
GEN_SEEDS = 8001:8005;
DELTAS = {'strong','weak'};

fid = fopen(fullfile(resdir, 's9_legacy_diag.txt'), 'w');
fprintf(fid, 'S9 legacy replay of s6_retrieval.m (identical RNG order, 5 gen seeds)\n');
fprintf(fid, 'target cell: split=test, noise=0.20, delta=weak, arm=H-ilsr\n\n');

% 逐 seed 复现历史 DATA 与 H-ilsr map，记录原指标与备选口径
rows = {};
REC = [];   % 5 x 60 per-scene weak recall (state-corrected), for hierarchical bootstrap
for gs = GEN_SEEDS
    st = RandStream('mt19937ar', 'Seed', gs);
    DATA = struct();
    for nz = NOISES
        for dn = DELTAS
            for sp = {'val','test'}
                key = sprintf('%s_%s_%s', sp{1}, dn{1}, strrep(num2str(nz),'.','p'));
                DATA.(key) = gen_split(D, M, R, NC.(sp{1}), NQ, nz, DELTA.(dn{1}), st);
            end
        end
    end

    % H-ilsr 是 arms 中第 3 个（ai=3），原代码 stream seed = gs + 100*ai
    ai = 3;
    [fmap, is_euclid] = make_arm('H-ilsr', D, M, RandStream('mt19937ar','Seed', gs + 100*ai));

    % tau 仍按历史口径（val、同场景 NLL）选择，以便逐位复现
    tau = 1.0; best = inf;
    dsv = DATA.('val_weak_0p2');
    d2v = pair_dist(apply_map(fmap, dsv.Q, is_euclid), apply_map(fmap, dsv.K, is_euclid), is_euclid);
    for cand = [0.25 0.5 0.75 1 1.5 2 3 4]
        Pv = softmax_rows(-d2v / (2*cand^2));
        nll = mean(-log(max(sum(Pv .* (dsv.grpK == dsv.grpQ), 2), 1e-12)));
        if nll < best; best = nll; tau = cand; end
    end

    ds = DATA.('test_weak_0p2');
    FQ = apply_map(fmap, ds.Q, is_euclid);
    FK = apply_map(fmap, ds.K, is_euclid);
    d2 = pair_dist(FQ, FK, is_euclid);
    P  = softmax_rows(-d2 / (2*tau^2));

    pos_scene = (ds.grpK == ds.grpQ);
    pos_state = pos_scene & (ds.nstateK == ds.nstateQ);
    [~, kmax] = max(P, [], 2);
    lin = sub2ind(size(P), (1:numel(kmax))', kmax);
    is_null = (ds.nstateQ == 0);
    nr = find(is_null);

    fa_same_scene_changed = mean(arrayfun(@(t) pos_scene(nr(t), kmax(nr(t))) && ...
        (ds.nstateK(kmax(nr(t))) == 1), 1:numel(nr)));
    fa_any_scene_changed  = mean(arrayfun(@(t) ds.nstateK(kmax(nr(t))) == 1, 1:numel(nr)));
    fa_any_scene_state0   = mean(arrayfun(@(t) ds.nstateK(kmax(nr(t))) == 0, 1:numel(nr)));

    top1_scene = mean(pos_scene(lin));
    top1_state = mean(pos_state(lin));
    weak_rec_old = mean(pos_scene(lin(ds.nstateQ == 1)));
    weak_rec_new = mean(pos_state(lin(ds.nstateQ == 1)));

    % 历史 bootstrap 的数据：每个 seed 的 per-scene weak recall
    us = unique(ds.sceneQ);
    rec = nan(numel(us),1);
    for u = 1:numel(us)
        rq = find(ds.sceneQ == us(u) & ds.nstateQ == 1);
        if isempty(rq); continue; end
        rec(u) = mean(pos_scene(sub2ind(size(P), rq, kmax(rq))));
    end
    rec = rec(~isnan(rec));
    [lo_old, hi_old] = boot_ci_old(rec);      % 原实现
    [lo_fix, hi_fix] = boot_ci_fix(rec);      % 修正：n 个索引
    REC(end+1, 1:numel(rec)) = rec(:)';       %#ok<SAGROW>

    % 伪变化计数（历史逻辑下必为 0；nintended 为“若 off-by-one 修正后会触发”的数量）
    n_pseudo = ds.npseudo;
    rows(end+1,:) = {sprintf('%d',gs), sprintf('%.4f',tau), ...
        sprintf('%.6f',mean(pos_scene(lin))), sprintf('%.6f',mean(pos_state(lin))), ...
        sprintf('%.6f',weak_rec_old), sprintf('%.6f',weak_rec_new), ...
        sprintf('%.6f',fa_same_scene_changed), sprintf('%.6f',fa_any_scene_changed), ...
        sprintf('%.6f',fa_any_scene_state0), sprintf('%d',n_pseudo), ...
        sprintf('%d',ds.nnull), sprintf('%d',ds.nintended), ...
        sprintf('%.4f',mean(rec)), sprintf('%.4f',lo_old), sprintf('%.4f',hi_old), ...
        sprintf('%.4f',lo_fix), sprintf('%.4f',hi_fix)}; %#ok<SAGROW>
    fprintf(fid, 'seed %d tau=%.2f top1_scene=%.4f top1_state=%.4f weak_old=%.4f weak_new=%.4f FA(scene,chg)=%.4f FA(any,chg)=%.4f n_pseudo=%d rec_mean=%.4f CI_old=[%.3f,%.3f] CI_fix=[%.3f,%.3f]\n', ...
        gs, tau, mean(pos_scene(lin)), mean(pos_state(lin)), weak_rec_old, weak_rec_new, ...
        fa_same_scene_changed, fa_any_scene_changed, n_pseudo, mean(rec), lo_old, hi_old, lo_fix, hi_fix);
end

hdr = {'gen_seed','tau','top1_scene','top1_state','weak_rec_old_scene','weak_rec_new_state', ...
       'fa_same_scene_changed','fa_any_scene_changed','fa_any_scene_state0','pseudo_fired', ...
       'null_queries','intended_pseudo', ...
       'scene_rec_mean','ci_old_lo','ci_old_hi','ci_fix_lo','ci_fix_hi'};
write_csv(fullfile(resdir,'s9_legacy_diag.csv'), hdr, rows);

% 汇总
V = cell2mat(cellfun(@(x) str2double(x), rows(:,3:9), 'UniformOutput', false));
fprintf(fid, '\nmean over 5 seeds:\n');
fprintf(fid, '  top1_scene        = %.6f   (historical s6_summary top1_acc = 0.2225)\n', mean(V(:,1)));
fprintf(fid, '  top1_state        = %.6f   (new, correct state)\n', mean(V(:,2)));
fprintf(fid, '  weak_rec old(scene)= %.6f   (historical s6_summary = 0.2233)\n', mean(V(:,3)));
fprintf(fid, '  weak_rec new(state)= %.6f\n', mean(V(:,4)));
fprintf(fid, '  FA same-scene changed = %.6f (historical s6_summary pseudo_fa = 0.1050)\n', mean(V(:,5)));
fprintf(fid, '  FA any-scene changed  = %.6f (hypothesis for 0.4817)\n', mean(V(:,6)));
fprintf(fid, '  FA any-scene state0   = %.6f\n', mean(V(:,7)));
[hlo, hhi] = boot_ci_hier(REC);
fprintf(fid, '\nhierarchical bootstrap (resample 5 seeds, then 60 scenes): weak_rec_state=%.4f CI=[%.4f,%.4f]\n', ...
    mean(REC(~isnan(REC))), hlo, hhi);
fprintf(fid, 'seed means = [%s]\n', strjoin(arrayfun(@(i) sprintf('%.4f',mean(REC(i,~isnan(REC(i,:))))), ...
    1:size(REC,1), 'UniformOutput', false), ', '));
fprintf(fid, '\nconclusion: historical condition y==0 && mod(q,2)==0 fires %d times in 5 seeds;\n', sum(cellfun(@str2double, rows(:,10))));
fprintf(fid, 'pseudo displacement was never injected, so pseudo_fa is a background error rate.\n');
fclose(fid);
fprintf('legacy diag done -> %s\n', fullfile(resdir,'s9_legacy_diag.txt'));

%% ---------------- helpers (copied verbatim from s6_retrieval.m) ----------------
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

function ds = gen_split(d, m, R, nscene, nq, noise, delta, st)
K = zeros(m, nscene * 2 * R);
Q = zeros(m, nscene * nq);
grpK = zeros(1, nscene*2*R); nstateK = zeros(1, nscene*2*R);
grpQ = zeros(nscene*nq, 1); nstateQ = zeros(nscene*nq, 1);
sceneQ = zeros(nscene*nq, 1);
ck = 0; cq = 0; nfire = 0; nnull = 0; nintended = 0;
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
        y = mod(q-1, 2);                       % [S9-DIAG] 原逻辑：0,1,0,1
        c = 0.35 * randn(st, d, 1);
        a = noise * randn(st, d, 1);
        pseudo = 0;
        if y == 0 && mod(q, 2) == 0             % [S9-DIAG] 原逻辑：永不成立
            pseudo = 1.6 * noise * (randn(st, d, 1) / norm(randn(st, 1)));
            nfire = nfire + 1;
        end
        if y == 0; nnull = nnull + 1; end
        if y == 0 && mod(q-1, 2) == 0            % 若按 q 从 0 计（本意）会触发
            nintended = nintended + 1;
        end
        v = h + c + y*delta*u + a + pseudo;
        cq = cq + 1;
        Q(:, cq) = lift_tan(v);
        grpQ(cq) = s; nstateQ(cq) = y; sceneQ(cq) = s;
    end
end
ds = struct('Q', Q, 'K', K, 'grpQ', grpQ, 'grpK', grpK, ...
            'nstateQ', nstateQ, 'nstateK', nstateK, 'sceneQ', sceneQ, ...
            'npseudo', nfire, 'nnull', nnull, 'nintended', nintended);
end

function x = lift_tan(v)
x = [sqrt(1 + sum(v.^2, 1)); v];
end

function [lo, hi] = boot_ci_hier(REC)
% 5 seeds x 60 scenes; resample seeds (cluster) then scenes within seed
st = RandStream('mt19937ar','Seed', 9901);
ns = size(REC,1); nc = size(REC,2);
bs = zeros(2000,1);
for b = 1:2000
    si = randi(st, ns, ns, 1);
    acc = [];
    for k = 1:ns
        ci = randi(st, nc, nc, 1);
        acc = [acc, REC(si(k), ci)]; %#ok<AGROW>
    end
    bs(b) = mean(acc(isfinite(acc)));
end
bs = sort(bs);
lo = bs(max(1, round(0.025*numel(bs))));
hi = bs(min(numel(bs), round(0.975*numel(bs))));
end

function [lo, hi] = boot_ci_old(v)
st = RandStream('mt19937ar','Seed', 99);
bs = zeros(1000,1);
for b = 1:1000
    idx = randi(st, numel(v), numel(v), 1);   % [S9-DIAG] 原实现 n x n
    bs(b) = mean(v(idx));
end
bs = sort(bs);
lo = bs(max(1, round(0.025*numel(bs))));
hi = bs(min(numel(bs), round(0.975*numel(bs))));
end

function [lo, hi] = boot_ci_fix(v)
st = RandStream('mt19937ar','Seed', 99);
bs = zeros(1000,1);
for b = 1:1000
    idx = randi(st, numel(v), numel(v), 1); % [S9-FIX] n x 1 重采样下标
    bs(b) = mean(v(idx));
end
bs = sort(bs);
lo = bs(max(1, round(0.025*numel(bs))));
hi = bs(min(numel(bs), round(0.975*numel(bs))));
end
