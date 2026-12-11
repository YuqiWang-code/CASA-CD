%% s9_s6_fix.m — S9 修复版 S6：伪变化注入 / 同状态 pos / weak_rec / bootstrap / 随机基线
% 只读 ILSR/core，不修改 ILSR/ 下任何文件；输出全部写到 audit/results/。
% 相对历史 s6_retrieval.m 的修改均以 % [S9-FIX] 标注。
%
% 历史缺陷（证据见 ../S9_audit.md）：
%   (a) y=mod(q-1,2) 与 mod(q,2)==0 同时使用 -> 伪变化从未注入；
%   (b) pos=(grpK==grpQ) 只判场景不判状态 -> state 检索被高估；
%   (c) weak_rec 用同场景口径，与 strong 同式；
%   (d) BOOT 每次 gen_seed 覆盖 -> 汇总=最后 seed；且只做 scene 级 bootstrap；
%   (e) pseudo_fa 统计的是“同场景且 top1 是 changed”，不是伪变化误报；
%   (f) H-ilsr 是固定随机映射，从未训练，且只有一个随机 draw。
%
% 运行：cd audit/s9_fix && matlab -batch "s9_s6_fix"
% 快速语法自检：S9_QUICK=1 matlab -batch "s9_s6_fix"（1 个 gen seed / 1 个 noise）

clear; clc;
HERE  = fileparts(mfilename('fullpath'));
AUDIT = fileparts(HERE);
SIM   = fileparts(fileparts(AUDIT));
ILSR  = fullfile(SIM, 'ILSR');
addpath(fullfile(ILSR, 'core'));
resdir = fullfile(AUDIT, 'results');
if ~exist(resdir, 'dir'); mkdir(resdir); end

QUICK = strcmp(getenv('S9_QUICK'), '1');
D = 8; M = D + 1; R = 5; NQ = 4;
NOISES = 0.20;   % [S9-FIX] 缩小规模：只重跑受影响单元
DELTA  = struct('strong', 0.90, 'weak', 0.25);
NC     = struct('val', 40, 'test', 60);
GEN_SEEDS = 8001:8005;
DELTAS = {'strong','weak'};
N_RANDOM = 10;   % [S9-FIX] 随机基线 10 次
if QUICK
    GEN_SEEDS = 8001; NOISES = 0.20; DELTAS = {'weak'}; N_RANDOM = 5;
end

% ---------------------------------------------------------------- 数据生成
% [S9-FIX] 一次生成 clean/pseudo 两版，共享全部基础噪声；伪变化用独立 stream。
DATA = struct();
for gs = GEN_SEEDS
    st  = RandStream('mt19937ar', 'Seed', gs);        % 历史基础 stream，顺序不变
    stp = RandStream('mt19937ar', 'Seed', 9100 + gs); % [S9-FIX] 伪变化独立 stream
    for nz = NOISES
        for dn = DELTAS
            for sp = {'val','test'}
                key = sprintf('gs%d_%s_%s_%s', gs, sp{1}, dn{1}, strrep(num2str(nz),'.','p'));
                [dsC, dsP] = gen_pair(D, M, R, NC.(sp{1}), NQ, nz, DELTA.(dn{1}), st, stp);
                dsC.is_pseudo = false(size(dsC.nstateQ));
                dsC.pseudo_norm = zeros(size(dsC.nstateQ));
                DATA.(key).clean  = dsC;
                DATA.(key).pseudo = dsP;
            end
        end
    end
end

diagf = fopen(fullfile(resdir, 's9_s6_diag.txt'), 'w');
fprintf(diagf, 'S9 S6 修复版诊断\n');
fprintf(diagf, 'MATLAB %s, quick=%d, gen_seeds=%s, noises=%s\n\n', ...
    version, QUICK, mat2str(GEN_SEEDS), mat2str(NOISES));
assert_known(diagf);
assert_pseudo(DATA, GEN_SEEDS, NOISES, DELTAS, diagf);

% ---------------------------------------------------------------- 评估
rows = {};
BOOT = struct();
ARM_NAMES = {'H-id','H-iso','H-ilsr','E-orth'};
for gs = GEN_SEEDS
    for nz = NOISES
        for dn = DELTAS
            suf = strrep(num2str(nz),'.','p');
            tkey = sprintf('gs%d_test_%s_%s', gs, dn{1}, suf);
            vkey = sprintf('gs%d_val_%s_%s',  gs, dn{1}, suf);
            dsC = DATA.(tkey).clean;  dsP = DATA.(tkey).pseudo;
            dsv = DATA.(vkey).clean;

            for ai = 1:numel(ARM_NAMES)
                aname = ARM_NAMES{ai};
                [fmap, is_eu] = make_arm(aname, D, M, RandStream('mt19937ar','Seed', gs + 100*ai));
                tau = pick_tau(fmap, is_eu, dsv);
                mC = eval_arm(fmap, is_eu, dsC, tau);
                mP = eval_arm(fmap, is_eu, dsP, tau);
                rows = add_rows(rows, gs, nz, dn{1}, aname, 'clean',  tau, mC);
                rows = add_rows(rows, gs, nz, dn{1}, aname, 'pseudo', tau, mP);
                if nz == 0.20 && strcmp(dn{1},'weak')
                    BOOT = put_boot4(BOOT, aname, gs, mC.ps, mP.ps);
                end
            end

            % [S9-FIX] H-ilsr 随机基线：独立随机 draw 集合
            eC = struct('top1_scene',[], 'top1_state',[], 'top1_state_given_scene',[], ...
                        'scene_rec_changed',[], 'state_rec',[], 'state_cond_acc',[], ...
                        'auc_global',[], 'fa_hist',[], 'fa_cond',[], 'n_pseudo',[], ...
                        'pseudo_norm_mean',[], 'n_queries',[]);
            psC = []; psP = []; eP = eC;   % [S9-FIX] pseudo 也做独立 ensemble
            for r = 1:N_RANDOM
                [fmap, is_eu] = make_arm('H-ilsr', D, M, ...
                    RandStream('mt19937ar','Seed', gs + 1000 + r));
                tau = pick_tau(fmap, is_eu, dsv);
                mC = eval_arm(fmap, is_eu, dsC, tau);
                mP = eval_arm(fmap, is_eu, dsP, tau);
                eC = cat_ens(eC, mC); eP = cat_ens(eP, mP);
                psC = cat_ps(psC, mC.ps); psP = cat_ps(psP, mP.ps);
            end
            ensC = ens_mean(eC); ensP = ens_mean(eP);
            rows = add_rows(rows, gs, nz, dn{1}, 'H-ilsr-Random10', 'clean',  NaN, ensC);
            rows = add_rows(rows, gs, nz, dn{1}, 'H-ilsr-Random10', 'pseudo', NaN, ensP);
            if nz == 0.20 && strcmp(dn{1},'weak')
                BOOT = put_boot4(BOOT, 'H-ilsr-Random10', gs, psC, psP);
            end
        end
    end
end

hdr = {'gen_seed','noise','delta','arm','variant','tau','top1_scene','top1_state', ...
       'top1_state_given_scene','scene_rec_changed','state_rec','state_cond_acc', ...
       'auc_global','fa_hist','fa_cond','n_pseudo','pseudo_norm_mean','n_queries', ...
       'ens_std_top1_state','ens_std_state_cond','ens_std_fa_cond'};
write_csv(fullfile(resdir, 's9_s6_runs.csv'), hdr, rows);

% ---------------------------------------------------------------- 汇总
fprintf(diagf, '\n=== 关键单元：test / noise=0.20 / delta=weak（gen seed 均值）===\n');
fprintf(diagf, '%-16s %-7s %9s %9s %9s %9s %9s %9s %9s %9s\n', ...
    'arm','variant','top1_scn','top1_st','st|scn','scene_rec','state_rec','fa_hist','fa_cond','auc');
ALL_ARMS = [ARM_NAMES, {'H-ilsr-Random10'}];
for ai = 1:numel(ALL_ARMS)
    aname = ALL_ARMS{ai};
    for variant = {'clean','pseudo'}
        sel = strcmp(rows(:,4), aname) & strcmp(rows(:,5), variant{1}) & ...
              abs(str2double(rows(:,2)) - 0.20) < 1e-9 & strcmp(rows(:,3), 'weak');
        R = rows(sel, :);
        if isempty(R); continue; end
        V = str2double(R(:,7:15));
        fprintf(diagf, '%-16s %-7s %9.4f %9.4f %9.4f %9.4f %9.4f %9.4f %9.4f %9.4f\n', ...
            aname, variant{1}, mean(V(:,1)), mean(V(:,2)), mean(V(:,3)), ...
            mean(V(:,4)), mean(V(:,5)), mean(V(:,6)), mean(V(:,7)), mean(V(:,8)));
    end
end

% ---------------------------------------------------------------- bootstrap
brows = {};
metrics = {'top1_state','state_cond_acc','pseudo_fa_cond','clean_fa_cond'};
for ai = 1:numel(ALL_ARMS)
    aname = ALL_ARMS{ai};
    fld = strrep(aname, '-', '_');
    if ~isfield(BOOT, fld); continue; end
    for mi = 1:numel(metrics)
        S = BOOT.(fld).(metrics{mi});
        if isempty(S); continue; end
        [m, hlo, hhi, nlo, nhi] = boot_hier(S);
        brows(end+1,:) = {aname, metrics{mi}, sprintf('%.6f',m), ...
            sprintf('%.6f',hlo), sprintf('%.6f',hhi), ...
            sprintf('%.6f',nlo), sprintf('%.6f',nhi), ...
            sprintf('%.4f',(hhi-hlo)/max(nhi-nlo,eps)), ...
            sprintf('%d',size(S,1)), sprintf('%d',size(S,2))}; %#ok<SAGROW>
        fprintf(diagf, 'BOOT %-16s %-16s mean=%.4f hier=[%.4f,%.4f] naive=[%.4f,%.4f] width_ratio=%.2f\n', ...
            aname, metrics{mi}, m, hlo, hhi, nlo, nhi, (hhi-hlo)/max(nhi-nlo,eps));
    end
end
write_csv(fullfile(resdir,'s9_s6_boot.csv'), ...
    {'arm','metric','mean','hier_lo','hier_hi','naive_lo','naive_hi','width_ratio','n_seeds','n_scenes'}, brows);

sel = strcmp(rows(:,4),'H-ilsr') & strcmp(rows(:,5),'clean') & ...
      abs(str2double(rows(:,2))-0.20)<1e-9 & strcmp(rows(:,3),'weak');
V = str2double(rows(sel,7:15));
fprintf(diagf, '\nH-ilsr clean weak .20: 5-seed top1_state mean=%.4f, seed spread=[%.4f,%.4f]\n', ...
    mean(V(:,2)), min(V(:,2)), max(V(:,2)));
fprintf(diagf, '历史 s6_summary 的 CI 均值来自最后一个 gen_seed，而不是 5 个 seed 的汇总。\n');
fclose(diagf);
fprintf('S9 S6 fix done -> %s\n', fullfile(resdir,'s9_s6_diag.txt'));

% ================================================================ helpers
function [dsC, dsP] = gen_pair(d, m, R, nscene, nq, noise, delta, st, stp)
K = zeros(m, nscene*2*R); Q0 = zeros(m, nscene*nq); QP = zeros(m, nscene*nq);
grpK = zeros(1,nscene*2*R); nstateK = zeros(1,nscene*2*R);
grpQ = zeros(nscene*nq,1); nstateQ = zeros(nscene*nq,1); sceneQ = zeros(nscene*nq,1);
isp = false(nscene*nq,1); pnorm = zeros(nscene*nq,1);
ck = 0; cq = 0;
for s = 1:nscene
    h = randn(st, d, 1); h = 1.2*h/norm(h);
    u = randn(st, d, 1); u = u/norm(u);
    for state = 0:1
        for r = 1:R
            c = 0.35*randn(st, d, 1); a = noise*randn(st, d, 1);
            v = h + c + state*delta*u + a;
            ck = ck + 1; K(:,ck) = lift_tan(v);
            grpK(ck) = s; nstateK(ck) = state;
        end
    end
    for q = 1:nq
        y = mod(q-1, 2);
        c = 0.35*randn(st, d, 1); a = noise*randn(st, d, 1);
        % [S9-FIX] 显式伯努利伪变化；只作用于 null query；独立 stream 不影响基础数据
        is_p = (y == 0) && (rand(stp) < 0.5);
        pv = zeros(d,1); pn = 0;
        if is_p
            dir = randn(stp, d, 1); dir = dir/norm(dir);
            pv = 1.6*noise*dir; pn = norm(pv);
        end
        v0 = h + c + y*delta*u + a;
        cq = cq + 1;
        Q0(:,cq) = lift_tan(v0); QP(:,cq) = lift_tan(v0 + pv);
        grpQ(cq) = s; nstateQ(cq) = y; sceneQ(cq) = s;
        isp(cq) = is_p; pnorm(cq) = pn;
    end
end
common = struct('K',K,'grpK',grpK,'nstateK',nstateK,'grpQ',grpQ, ...
                'nstateQ',nstateQ,'sceneQ',sceneQ);
dsC = common; dsC.Q = Q0;
dsP = common; dsP.Q = QP; dsP.is_pseudo = isp; dsP.pseudo_norm = pnorm;
end

function x = lift_tan(v)
x = [sqrt(1 + sum(v.^2,1)); v];
end

function [fmap, is_euclid] = make_arm(name, d, m, st)
is_euclid = false;
switch name
    case 'H-id'
        fmap = eye(m);
    case 'H-iso'
        Rm = lorentz_rotation(rotation_givens(0.8*randn(st, d*(d-1)/2, 1)));
        Bm = lorentz_boost(0.8*randn(st, d, 1));
        fmap = Bm*Rm;
    case 'H-ilsr'
        Rm = lorentz_rotation(rotation_givens(0.8*randn(st, d*(d-1)/2, 1)));
        Bm = lorentz_boost(0.8*randn(st, d, 1));
        fmap = 0.4*eye(m) + 0.2*Rm + 0.2*Bm + 0.2*(Bm*Rm);
    case 'E-orth'
        A = randn(st, d, d); [U,~,V] = svd(A); fmap = U*V'; is_euclid = true;
end
end

function Y = apply_map(fmap, X, is_euclid)
if is_euclid
    Y = fmap*X(2:end,:);
else
    Y = lorentz_normalize(fmap*X);
end
end

function d2 = pair_dist(FQ, FK, is_euclid)
if is_euclid
    d2 = zeros(size(FQ,2), size(FK,2));
    for i = 1:size(FQ,2)
        dd = FQ(:,i) - FK;
        d2(i,:) = sum(dd.^2,1);
    end
else
    d2 = lorentz_dist2(FQ, FK);
end
end

function P = softmax_rows(Z)
Z = Z - max(Z,[],2);
E = exp(Z); P = E./sum(E,2);
end

function tau = pick_tau(fmap, is_eu, dsv)
% [S9-FIX] 用 val 的“同场景且同状态”NLL 选 tau（历史只用同场景）
FQ = apply_map(fmap, dsv.Q, is_eu); FK = apply_map(fmap, dsv.K, is_eu);
d2 = pair_dist(FQ, FK, is_eu);
pos = (dsv.grpK == dsv.grpQ) & (dsv.nstateK == dsv.nstateQ);
tau = 1.0; best = inf;
for cand = [0.1 0.25 0.5 0.75 1 1.5 2 4]
    P = softmax_rows(-d2/(2*cand^2));
    hit = sum(P .* pos, 2);
    nll = mean(-log(max(hit,1e-12)));
    if nll < best; best = nll; tau = cand; end
end
end

function m = eval_arm(fmap, is_eu, ds, tau)
FQ = apply_map(fmap, ds.Q, is_eu); FK = apply_map(fmap, ds.K, is_eu);
d2 = pair_dist(FQ, FK, is_eu);
P = softmax_rows(-d2/(2*tau^2));
[~, kmax] = max(P, [], 2);
n = numel(kmax);
lin = sub2ind(size(P), (1:n)', kmax);
pos_scene = (ds.grpK == ds.grpQ);
pos_state = pos_scene & (ds.nstateK == ds.nstateQ);
changed = (ds.nstateQ == 1);
nullq = (ds.nstateQ == 0);
m.top1_scene = mean(pos_scene(lin));
m.top1_state = mean(pos_state(lin));
if m.top1_scene > 0; m.top1_state_given_scene = m.top1_state/m.top1_scene; else; m.top1_state_given_scene = NaN; end
m.scene_rec_changed = mean(pos_scene(lin(changed)));
m.state_rec = mean(pos_state(lin(changed)));
m.auc_global = auc_score(-d2(:), pos_state(:));

% [S9-FIX] 场景内状态判别：正确状态最近键 vs 错误状态最近键
rowsCh = find(changed); acc = nan(numel(rowsCh),1);
for t = 1:numel(rowsCh)
    i = rowsCh(t); idx = find(ds.grpK == ds.grpQ(i));
    i1 = idx(ds.nstateK(idx) == 1); i0 = idx(ds.nstateK(idx) == 0);
    acc(t) = min(d2(i,i1)) < min(d2(i,i0));
end
m.state_cond_acc = mean(acc);

% 伪变化 / 干净 null 的“状态误报”率：错误状态最近键比正确状态更近
rowsP = find(ds.is_pseudo & nullq);
if ~isempty(rowsP)
    fa = false(numel(rowsP),1); hist = false(numel(rowsP),1);
    for t = 1:numel(rowsP)
        i = rowsP(t); idx = find(ds.grpK == ds.grpQ(i));
        i1 = idx(ds.nstateK(idx) == 1); i0 = idx(ds.nstateK(idx) == 0);
        fa(t) = min(d2(i,i1)) < min(d2(i,i0));
        hist(t) = pos_scene(i,kmax(i)) && (ds.nstateK(kmax(i)) == 1);
    end
    m.fa_cond = mean(fa); m.fa_hist = mean(hist);
else
    m.fa_cond = NaN; m.fa_hist = NaN;
end
rowsN = find(~ds.is_pseudo & nullq);
if ~isempty(rowsN)
    fa = false(numel(rowsN),1); hist = false(numel(rowsN),1);
    for t = 1:numel(rowsN)
        i = rowsN(t); idx = find(ds.grpK == ds.grpQ(i));
        i1 = idx(ds.nstateK(idx) == 1); i0 = idx(ds.nstateK(idx) == 0);
        fa(t) = min(d2(i,i1)) < min(d2(i,i0));
        hist(t) = pos_scene(i,kmax(i)) && (ds.nstateK(kmax(i)) == 1);
    end
    m.clean_fa_cond = mean(fa); m.clean_fa_hist = mean(hist);
else
    m.clean_fa_cond = NaN; m.clean_fa_hist = NaN;
end
if isfield(ds,'is_pseudo') && any(ds.is_pseudo)
    m.fa_cond = m.fa_cond;  % pseudo-branch value
else
    m.fa_cond = m.clean_fa_cond;  % clean dataset has no pseudo
    m.fa_hist = m.clean_fa_hist;
end
m.n_pseudo = sum(ds.is_pseudo); m.pseudo_norm_mean = mean(ds.pseudo_norm(ds.is_pseudo));
if isnan(m.pseudo_norm_mean); m.pseudo_norm_mean = 0; end
m.n_queries = n;

% per-scene values for hierarchical bootstrap
ns = max(ds.grpQ);
ps.top1_state = nan(ns,1); ps.state_cond_acc = nan(ns,1);
ps.pseudo_fa_cond = nan(ns,1); ps.clean_fa_cond = nan(ns,1);
for s = 1:ns
    q = find(ds.grpQ == s);
    ps.top1_state(s) = mean(pos_state(sub2ind(size(pos_state), q, kmax(q))));
    ch = q(ds.nstateQ(q) == 1);
    if ~isempty(ch); ps.state_cond_acc(s) = mean(acc(ismember(rowsCh,ch))); end
    pq = q(ds.is_pseudo(q));
    if ~isempty(pq)
        v = false(numel(pq),1);
        for t = 1:numel(pq)
            i = pq(t); idx = find(ds.grpK == ds.grpQ(i));
            i1 = idx(ds.nstateK(idx) == 1); i0 = idx(ds.nstateK(idx) == 0);
            v(t) = min(d2(i,i1)) < min(d2(i,i0));
        end
        ps.pseudo_fa_cond(s) = mean(v);
    end
    cq = q(~ds.is_pseudo(q) & ds.nstateQ(q) == 0);
    if ~isempty(cq)
        v = false(numel(cq),1);
        for t = 1:numel(cq)
            i = cq(t); idx = find(ds.grpK == ds.grpQ(i));
            i1 = idx(ds.nstateK(idx) == 1); i0 = idx(ds.nstateK(idx) == 0);
            v(t) = min(d2(i,i1)) < min(d2(i,i0));
        end
        ps.clean_fa_cond(s) = mean(v);
    end
end
m.ps = ps;
m.std_top1_state = 0; m.std_state_cond = 0; m.std_fa_cond = 0;
end

function rows = add_rows(rows, gs, nz, dn, aname, variant, tau, m)
rows(end+1,:) = {sprintf('%d',gs), sprintf('%.6f',nz), dn, aname, variant, ...
    sprintf('%.6f',tau), sprintf('%.6f',m.top1_scene), sprintf('%.6f',m.top1_state), ...
    sprintf('%.6f',m.top1_state_given_scene), sprintf('%.6f',m.scene_rec_changed), ...
    sprintf('%.6f',m.state_rec), sprintf('%.6f',m.state_cond_acc), ...
    sprintf('%.6f',m.auc_global), sprintf('%.6f',m.fa_hist), sprintf('%.6f',m.fa_cond), ...
    sprintf('%d',m.n_pseudo), sprintf('%.6f',m.pseudo_norm_mean), sprintf('%d',m.n_queries), ...
    sprintf('%.6f',m.std_top1_state), sprintf('%.6f',m.std_state_cond), sprintf('%.6f',m.std_fa_cond)};
end

function e = cat_ens(e, m)
f = {'top1_scene','top1_state','top1_state_given_scene','scene_rec_changed','state_rec', ...
     'state_cond_acc','auc_global','fa_hist','fa_cond','n_pseudo','pseudo_norm_mean','n_queries'};
for i = 1:numel(f); e.(f{i})(end+1,1) = m.(f{i}); end
end

function ens = ens_mean(e)
f = fieldnames(e);
for i = 1:numel(f); ens.(f{i}) = mean(e.(f{i})); end
ens.std_top1_state = std(e.top1_state);
ens.std_state_cond = std(e.state_cond_acc);
ens.std_fa_cond = std(e.fa_cond);
end

function ps = cat_ps(ps, p)
if isempty(ps); ps = p; return; end
f = fieldnames(p);
for i = 1:numel(f); ps.(f{i})(:,end+1) = p.(f{i}); end
end

function BOOT = put_boot4(BOOT, aname, gs, psC, psP)
fld = strrep(aname, '-', '_');
if ~isfield(BOOT, fld); BOOT.(fld) = struct(); end
idx = gs - 8000;
psC = mean_ps(psC); psP = mean_ps(psP);
BOOT = put1(BOOT, fld, 'top1_state', idx, psC.top1_state);
BOOT = put1(BOOT, fld, 'state_cond_acc', idx, psC.state_cond_acc);
BOOT = put1(BOOT, fld, 'pseudo_fa_cond', idx, psP.pseudo_fa_cond);
BOOT = put1(BOOT, fld, 'clean_fa_cond', idx, psC.clean_fa_cond);
end

function q = mean_ps(p)
f = fieldnames(p); q = struct();
for i = 1:numel(f)
    q.(f{i}) = mean(p.(f{i}), 2, 'omitnan');
end
end

function BOOT = put1(BOOT, fld, metric, idx, v)
if ~isfield(BOOT.(fld), metric); BOOT.(fld).(metric) = nan(5, numel(v)); end
BOOT.(fld).(metric)(idx, :) = v(:)';
end

function [m, hlo, hhi, nlo, nhi] = boot_hier(S)
S = S(:, any(isfinite(S),1));
ns = size(S,1); nc = size(S,2);
st = RandStream('mt19937ar','Seed', 12345);
bs = zeros(2000,1); bn = zeros(2000,1);
for b = 1:2000
    acc = [];
    for k = 1:ns
        si = randi(st, ns, ns, 1);
        ci = randi(st, nc, nc, 1);
        v = S(si(k), ci); acc = [acc, v(isfinite(v))]; %#ok<AGROW>
    end
    bs(b) = mean(acc);
    ci2 = randi(st, numel(S), numel(S), 1);
    vv = S(ci2); bn(b) = mean(vv(isfinite(vv)));
end
bs = sort(bs); bn = sort(bn);
m = mean(S(isfinite(S)));
hlo = bs(max(1,round(0.025*2000))); hhi = bs(round(0.975*2000));
nlo = bn(max(1,round(0.025*2000))); nhi = bn(round(0.975*2000));
end

function assert_known(fid)
d = 8; delta = 0.25;
h = [1; zeros(d-1,1)]; u = [0; 1; zeros(d-2,1)];
K = [lift_tan(h), lift_tan(h + delta*u)];
Q = lift_tan(h + 0.4*delta*u);          % 同场景；真实状态=1，但更靠近 state0
nstateK = [0 1];
d2 = lorentz_dist2(Q, K);
[~, kmax] = min(d2);
pos_scene = true;
pos_state = (nstateK(kmax) == 1);
fprintf(fid, '[ASSERT known] query at 0.4*delta: kmax=%d, pos_scene=%d, pos_state=%d\n', ...
    kmax, pos_scene, pos_state);
assert(pos_scene && ~pos_state, 'known-answer: historical pos true but state false');
fprintf(fid, '  PASS: 历史 pos=(grpK==grpQ) 会把同场景/错状态判为正确。\n');
end

function assert_pseudo(DATA, seeds, noises, deltas, fid)
np = 0; nn = 0; mn = inf; mx = 0;
for gs = seeds
    for nz = noises
        for dn = deltas
            ds = DATA.(sprintf('gs%d_test_%s_%s', gs, dn{1}, strrep(num2str(nz),'.','p'))).pseudo;
            np = np + sum(ds.is_pseudo); nn = nn + numel(ds.is_pseudo);
            if any(ds.is_pseudo)
                mn = min(mn, min(ds.pseudo_norm(ds.is_pseudo)));
                mx = max(mx, max(ds.pseudo_norm(ds.is_pseudo)));
            end
            assert(all(ds.nstateQ(ds.is_pseudo) == 0), 'pseudo only on null queries');
        end
    end
end
fprintf(fid, '[ASSERT pseudo] injected=%d / queries=%d (%.3f), |pseudo| in [%.4f,%.4f]\n', ...
    np, nn, np/nn, mn, mx);
assert(np > 0, 'pseudo must be injected');
fprintf(fid, '  PASS: 伪变化确实注入且只落在 null query；历史代码注入数为 0。\n');
end
