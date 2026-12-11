%% lc5_change_task.m -- LC5: two-temporal synthetic change detection (doc §12).
clear; clc;
HERE = fileparts(mfilename('fullpath')); addpath(genpath(fullfile(HERE,'..')));
OUT = fullfile(HERE,'..','results'); FIG = fullfile(HERE,'..','figures');
if ~exist(OUT,'dir'), mkdir(OUT); end
if ~exist(FIG,'dir'), mkdir(FIG); end
P = struct('d',8,'H',32,'W',32,'steps',200,'bs',2,'seeds',2333:2335,'lrs',[3e-3 3e-2],'fdh',1e-6);
arms = {'Pixel-D','Local-D','E-Plain','H-Plain-LC','H-Rep-LC'};
rng(2025); P.W0 = 0.4*randn(P.d,2*P.d)/sqrt(2*P.d);
[TR,VA,TE] = build_sets(P);
rows = {}; strat = {};
for a = 1:numel(arms)
    best = inf; lr = P.lrs(1);
    for lrx = P.lrs
        rng(555); st = init_arm(arms{a},P);
        st = train_arm(st, arms{a}, TR, lrx, 80, P);
        v = eval_loss(st, arms{a}, VA, P);
        if v < best, best = v; lr = lrx; end
    end
    for sd = P.seeds
        rng(sd*13); st = init_arm(arms{a},P);
        st = train_arm(st, arms{a}, TR, lr, P.steps, P);
        m = eval_arm(st, arms{a}, TE, P);
        rows(end+1,:) = {arms{a}, sd, lr, m.auprc, m.f1, m.recall, m.precision, m.weak_recall, m.pseudo_fpr, m.bg_fpr};
        for fam = 1:3
            mm = eval_family(st, arms{a}, TE, fam, P);
            strat(end+1,:) = {arms{a}, TE.names{fam}, sd, mm.f1, mm.auprc, mm.weak_recall, mm.pseudo_fpr};
        end
        fprintf('%-12s seed %d lr %.0e AP %.3f F1 %.3f weak %.3f pseudo %.3f\n', arms{a}, sd, lr, m.auprc, m.f1, m.weak_recall, m.pseudo_fpr);
    end
end
write_csv(fullfile(OUT,'lc5_runs.csv'), {'arm','seed','lr','auprc','f1','recall','precision','weak_recall','pseudo_fpr','bg_fpr'}, rows);
write_csv(fullfile(OUT,'lc5_stratified.csv'), {'arm','family','seed','f1','auprc','weak_recall','pseudo_fpr'}, strat);
fid = fopen(fullfile(OUT,'lc5_summary.txt'),'w');
fprintf(fid,'LC5 synthetic change detection: 5 arms x 4 seeds, 400 Adam steps (FD gradients), d=8, 32x32\n');
for a = 1:numel(arms)
    idx = strcmp(rows(:,1), arms{a});
    fprintf(fid,'%-12s AP=%.3f (+-%.3f) F1=%.3f (+-%.3f) weak_recall=%.3f pseudo_fpr=%.3f bg_fpr=%.3f\n', arms{a}, ...
        mean(cell2mat(rows(idx,4))), std(cell2mat(rows(idx,4))), mean(cell2mat(rows(idx,5))), std(cell2mat(rows(idx,5))), ...
        mean(cell2mat(rows(idx,8))), mean(cell2mat(rows(idx,9))), mean(cell2mat(rows(idx,10))));
end
i1 = strcmp(rows(:,1),'H-Rep-LC'); i2 = strcmp(rows(:,1),'H-Plain-LC');
dv = cell2mat(rows(i1,4)) - cell2mat(rows(i2,4));
fprintf(fid,'H-Rep-LC - H-Plain-LC AP per seed: %s mean %.3e wins %d/%d\n', mat2str(dv',3), mean(dv), sum(dv>0), numel(dv));
fprintf(fid,'positive controls: Pixel-D AP=%.3f Local-D AP=%.3f\n', ...
    mean(cell2mat(rows(strcmp(rows(:,1),'Pixel-D'),4))), mean(cell2mat(rows(strcmp(rows(:,1),'Local-D'),4))));
fclose(fid);
fprintf('LC5 done\n');

%% ---------------- data ----------------
function [TR,VA,TE] = build_sets(P)
Wsub = 0.7*randn(P.d,3)/sqrt(3);
TR = make_set(96,P,Wsub,1); VA = make_set(32,P,Wsub,2); TE = make_set(36,P,Wsub,3);
TE.names = {'region','weak_edge','drift_pseudo'};
end

function S = make_set(n,P,Wsub,split)
rng(7000+split); S.X = cell(1,n); S.T = cell(1,n); S.M = cell(1,n); S.Pm = cell(1,n); S.fam = zeros(1,n);
for i=1:n
    fam = mod(i-1,3)+1; S.fam(i) = fam;
    [D,T,M,Pm] = one_scene(P,Wsub,fam);
    S.X{i} = [D;T]; S.T{i} = M; S.M{i} = M; S.Pm{i} = Pm;
end
end

function [D,T,M,Pm] = one_scene(P,Wsub,fam)
d = P.d; H = P.H; W = P.W;
Hbg = smooth_field(d,H,W); BA = 0.05*randn(d,1); BB = 0.05*randn(d,1);
A = Hbg + BA + 0.08*randn(d,H,W);
M = false(H,W); [xx,yy] = meshgrid(1:W,1:H);
switch fam
    case 1
        for r=1:2
            rr = randi([5 10]); cx = randi([rr+1 W-rr]); cy = randi([rr+1 H-rr]);
            M = M | (((xx-cx).^2+(yy-cy).^2) <= rr^2);
        end
        amp = 1.0;
    case 2
        j = randi([8 W-8]); M(:, max(1,j-1):min(W,j+1)) = true; M(1:3,1:3) = true; amp = 0.3;
    otherwise
        amp = 0;
end
rvec = randn(3,1); uvec = Wsub*rvec/norm(rvec);
u = repmat(reshape(uvec,d,1,1),[1 H W]);
B = Hbg + BB + 0.08*randn(d,H,W);
if any(M(:)), B = B + amp*reshape(M,1,H,W).*u; end
Pm = pseudo_mask(M,H,W);
B = B + reshape(Pm,1,H,W).*(0.4*randn(d,H,W)) + reshape(Pm,1,H,W).*reshape(0.3*randn(d,1),d,1,1);
D = abs(B-A); T = (A+B)/2;
end

function Pm = pseudo_mask(M,H,W)
Pm = false(H,W);
for k=1:12
    i = randi(H); j = randi(W);
    if ~M(i,j), Pm(max(1,i-1):min(H,i+1), max(1,j-1):min(W,j+1)) = true; end
end
end

function z = smooth_field(d,H,W)
k = [1 2 3 2 1]/9; z = zeros(d,H,W);
for c=1:d, n0 = randn(H,W); z(c,:,:) = conv2(n0,k,'same'); end
z = 1.2*z/max(std(z(:)),1e-9);
end

%% ---------------- model ----------------
function st = init_arm(arm,P)
d = P.d;
switch arm
    case 'Pixel-D', st.a = 1; st.b = -1;
    case 'Local-D', st.k = 0.05*rand(3,3); st.w = 0.01*ones(d,1); st.b = -1;
    case 'E-Plain', st.k = 0.05*rand(3,3); st.w = 0.01*ones(d,1); st.b = -1;
    case 'H-Plain-LC', st.u = 0.05*rand(3,3); st.w = 0.01*ones(d,1); st.b = -1;
    case 'H-Rep-LC'
        st.th.theta_c = inv_softplus(0.025*ones(3,3)); st.th.theta_c(2,2)=inv_softplus(0.30);
        st.th.theta_h = inv_softplus(0.025*[1 1]); st.th.theta_v = inv_softplus(0.025*[1 1]);
        st.th.theta_i = inv_softplus(0.30); st.w = 0.01*ones(d,1); st.b = -1;
end
end

function v = pack(st,arm)
switch arm
    case 'Pixel-D'
        v = [st.a; st.b];
    case {'Local-D','E-Plain'}
        v = [st.k(:); st.w; st.b];
    case 'H-Plain-LC'
        v = [st.u(:); st.w; st.b];
    case 'H-Rep-LC'
        v = [st.th.theta_c(:); st.th.theta_h(:); st.th.theta_v(:); st.th.theta_i; st.w; st.b];
end
end

function st = unpack(st,arm,v)
switch arm
    case 'Pixel-D'
        st.a = v(1); st.b = v(2);
    case {'Local-D','E-Plain'}
        d = numel(st.w); st.k = reshape(v(1:9),3,3); st.w = v(10:9+d); st.b = v(end);
    case 'H-Plain-LC'
        d = numel(st.w); st.u = reshape(v(1:9),3,3); st.w = v(10:9+d); st.b = v(end);
    case 'H-Rep-LC'
        d = numel(st.w); st.th.theta_c = reshape(v(1:9),3,3); st.th.theta_h = reshape(v(10:11),1,2);
        st.th.theta_v = reshape(v(12:13),1,2); st.th.theta_i = v(14);
        st.w = v(15:14+d); st.b = v(end);
end
end

function st = train_arm(st,arm,TR,lr,steps,P)
v = pack(st,arm); m = zeros(size(v)); s2 = zeros(size(v)); t = 0;
for it = 1:steps
    idx = randperm(numel(TR.X), P.bs);
    g = fd_grad(st, arm, TR, idx, P);
    t = t + 1;
    m = 0.9*m + 0.1*g; s2 = 0.999*s2 + 0.001*(g.^2);
    mh = m/(1-0.9^t); sh = s2/(1-0.999^t);
    v = pack(st,arm) - lr*mh./(sqrt(sh)+1e-8);
    st = unpack(st, arm, v);
end
end

function g = fd_grad(st,arm,TR,idx,P)
d = P.d; n = numel(pack(st,arm)); g = zeros(n,1); h = P.fdh;
v0 = pack(st,arm); L0 = batch_loss(st, arm, TR, idx, P);
for j = 1:n
    vp = v0; vp(j) = vp(j) + h; vn = v0; vn(j) = vn(j) - h;
    stp = unpack(st,arm,vp); stn = unpack(st,arm,vn);
    g(j) = (batch_loss(stp,arm,TR,idx,P) - batch_loss(stn,arm,TR,idx,P)) / (2*h);
end
end

function L = batch_loss(st,arm,TR,idx,P)
L = 0;
for b = idx
    logit = fwd_logit(st, arm, TR.X{b}, P); M = TR.T{b};
    p = 1./(1+exp(-logit));
    L = L + mean(-M.*log(p+1e-12) - (1-M).*log(1-p+1e-12),'all');
end
L = L/numel(idx);
end

function logit = fwd_logit(st, arm, X, P)
d = P.d;
switch arm
    case 'Pixel-D'
        s = mean(X(1:d,:,:),1); logit = st.a*s + st.b;
    case 'Local-D'
        z = ekern(X(1:d,:,:), st.k); logit = sum(z.*reshape(st.w,d,1,1),1) + st.b;
    case 'E-Plain'
        z0 = stem(X,P); z = ekern(z0, st.k); logit = sum(z.*reshape(st.w,d,1,1),1) + st.b;
    case 'H-Plain-LC'
        z0 = stem(X,P); XL = lift(z0); kt = st.u; ks = st.u;
        [~, Y] = lkern(XL, kt, ks); logit = sum(Y(2:end,:,:).*reshape(st.w,d,1,1),1) + st.b;
    case 'H-Rep-LC'
        z0 = stem(X,P); XL = lift(z0); co = lc_coefficients(st.th); [kt, ks] = lc_fold(co);
        [~, Y] = lkern(XL, kt, ks); logit = sum(Y(2:end,:,:).*reshape(st.w,d,1,1),1) + st.b;
end
end

function z0 = stem(X,P)
d = P.d;
Z = [X(1:d,:,:); X(d+1:2*d,:,:)];
z0 = reshape(P.W0*reshape(Z,2*d,[]),d,size(X,2),size(X,3));
end

function XL = lift(z)
d = size(z,1); t = sqrt(1+sum(z.^2,1)); XL = cat(1,t,z);
end

function Y = ekern(X,k)
Y = zeros(size(X));
for dy=-1:1, for dx=-1:1, Y = Y + k(dy+2,dx+2)*replicate_shift(X,dy,dx); end, end
end

function [S, Y] = lkern(XL, kt, ks)
d = size(XL,1)-1; H = size(XL,2); W = size(XL,3);
T = zeros(1,H,W); Z = zeros(d,H,W);
for dy=-1:1, for dx=-1:1
    N = replicate_shift(XL,dy,dx);
    T = T + kt(dy+2,dx+2)*N(1,:,:);
    Z = Z + ks(dy+2,dx+2)*N(2:end,:,:);
end, end
S = cat(1,T,Z);
q = S(1,:,:).^2 - sum(S(2:end,:,:).^2,1);
Y = S ./ sqrt(q);
end

function L = eval_loss(st,arm,S,P)
L = 0;
for b=1:numel(S.X)
    logit = fwd_logit(st,arm,S.X{b},P); M = S.T{b};
    p = 1./(1+exp(-logit));
    L = L + mean(-M.*log(p+1e-12)-(1-M).*log(1-p+1e-12),'all');
end
L = L/numel(S.X);
end

function m = eval_arm(st,arm,TE,P)
scores = cell(1,numel(TE.X)); labs = cell(1,numel(TE.X)); pseudo = cell(1,numel(TE.X)); weak = cell(1,numel(TE.X));
for b=1:numel(TE.X)
    logit = fwd_logit(st,arm,TE.X{b},P);
    scores{b} = logit(:); labs{b} = TE.M{b}(:); pseudo{b} = TE.Pm{b}(:);
    weak{b} = (TE.fam(b)==2)*TE.M{b}(:);
end
S = cat(1,scores{:}); Mlab = cat(1,labs{:}); Pm = cat(1,pseudo{:}); Wk = cat(1,weak{:}) > 0;
M = metrics_binary(S, Mlab);
m.auprc = M.auprc; m.f1 = M.f1; m.recall = M.recall; m.precision = M.precision;
pos = Wk & Mlab > 0;
if any(pos), m.weak_recall = mean(S(pos) > 0); else, m.weak_recall = NaN; end
pm = Pm > 0 & Mlab == 0; m.pseudo_fpr = mean(S(pm) > 0);
bg = Pm == 0 & Mlab == 0; m.bg_fpr = mean(S(bg) > 0);
end

function m = eval_family(st,arm,TE,fam,P)
idx = find(TE.fam == fam); S = []; lab = []; pm = [];
for b = idx
    logit = fwd_logit(st,arm,TE.X{b},P);
    S = [S; logit(:)]; lab = [lab; TE.M{b}(:)]; pm = [pm; TE.Pm{b}(:)]; %#ok<AGROW>
end
M = metrics_binary(S, lab);
m.f1 = M.f1; m.auprc = M.auprc; m.weak_recall = NaN;
pos = lab > 0;
if fam==2 && any(pos), m.weak_recall = mean(S(pos) > 0); end
pmask = pm > 0 & lab == 0;
m.pseudo_fpr = mean(S(pmask) > 0);
end

function y = softplus(x), y = log1p(exp(-abs(x))) + max(x,0); end
function y = softplus_prime(x), y = 1./(1+exp(-x)); end
function t = inv_softplus(y), t = log(exp(y)-1); end
