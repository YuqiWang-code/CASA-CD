%% lc4_learning.m -- LC4: multi-branch training vs direct training of the same family.
% Doc §11. Four Lorentz/Euclidean arms, 7 model arms, paired seeds, same data/init/budget.
clear; clc;
HERE = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(HERE,'..')));
OUT = fullfile(HERE,'..','results'); FIG = fullfile(HERE,'..','figures');
if ~exist(OUT,'dir'), mkdir(OUT); end
if ~exist(FIG,'dir'), mkdir(FIG); end
P = struct('d',8,'H',32,'W',32,'steps',600,'bs',8,'seeds',2333:2337,'lrs',[1e-3 3e-3 1e-2]);
arms = {'E-Plain','E-Rep-LC','H-Plain-LC','H-Rep-LC','H-Rep-Init','H-Rep-Common','H-Rep-Duplicate'};
[TR, VA, TE, IP] = build_data(P);
% ---- lr selection (seed 2333, 150 steps) ----
lrsel = zeros(1, numel(arms));
for a = 1:numel(arms)
    best = inf; blr = P.lrs(end);
    for lr = P.lrs
        rng(999); st = init_arm(arms{a}, P);
        st = train_arm(st, arms{a}, TR, VA, lr, 150, P);
        v = eval_loss(st, arms{a}, VA, P);
        if v < best, best = v; blr = lr; end
    end
    lrsel(a) = blr;
end
% ---- final runs ----
rows = {};
for a = 1:numel(arms)
    for sd = P.seeds
        rng(sd*7); st = init_arm(arms{a}, P, sd);
        st = train_arm(st, arms{a}, TR, VA, lrsel(a), P.steps, P);
        m = eval_arm(st, arms{a}, TE, IP, P, TR);
        rows(end+1,:) = {arms{a}, sd, lrsel(a), m.test_mse, m.avoid, m.interp, m.general, m.qerr};
        fprintf('%-16s seed %d lr %.0e test %.4e avoid %.3f interp %.4f\n', arms{a}, sd, lrsel(a), m.test_mse, m.avoid, m.interp);
    end
end
write_csv(fullfile(OUT,'lc4_learning.csv'), {'arm','seed','lr','test_mse','avoid_ratio','interp_gain','general_gap','max_qerr'}, rows);
fid = fopen(fullfile(OUT,'lc4_summary.txt'),'w');
fprintf(fid,'LC4 RepVGG-style learning check: 7 arms x 5 paired seeds, 600 Adam steps, d=8, 32x32\n');
for a = 1:numel(arms)
    idx = strcmp(rows(:,1), arms{a});
    fprintf(fid,'%-16s test_mse=%.4e (+-%.2e) avoid=%.3f interp_gain=%.4f gen_gap=%.3f\n', arms{a}, ...
        mean(cell2mat(rows(idx,4))), std(cell2mat(rows(idx,4))), mean(cell2mat(rows(idx,5))), ...
        mean(cell2mat(rows(idx,6))), mean(cell2mat(rows(idx,7))));
end
i1 = strcmp(rows(:,1),'H-Rep-LC'); i2 = strcmp(rows(:,1),'H-Plain-LC');
d1 = real(cell2mat(rows(i1,4))) - real(cell2mat(rows(i2,4)));
fprintf(fid,'H-Rep-LC - H-Plain-LC per seed: %s | mean %.2e wins %d/%d\n', mat2str(d1',3), mean(d1), sum(d1>0), numel(d1));
i3 = strcmp(rows(:,1),'E-Rep-LC'); i4 = strcmp(rows(:,1),'E-Plain');
d2 = real(cell2mat(rows(i3,4))) - real(cell2mat(rows(i4,4)));
fprintf(fid,'E-Rep-LC - E-Plain per seed: %s | mean %.2e wins %d/%d\n', mat2str(d2',3), mean(d2), sum(d2<0), numel(d2));
fclose(fid);
fprintf('LC4 done\n');

%% ---------------- helpers ----------------
function [TR,VA,TE,IP] = build_data(P)
rng(4242); d=P.d; H=P.H; W=P.W;
W0 = 0.8*randn(d,d)/sqrt(d);
TR = make_set(160,d,H,W,W0); VA = make_set(32,d,H,W,W0); TE = make_set(32,d,H,W,W0);
IP = struct(); [IP.X, IP.T] = make_pair(20,d,H,W,W0);
end

function S = make_set(n,d,H,W,W0)
rng(100+n);
S = struct(); S.X = cell(1,n); S.T = cell(1,n);
for i=1:n
    z = smooth_scene(d,H,W);
    S.X{i} = lift(z); S.T{i} = lift(phi3(z,W0));
end
end

function [X,T] = make_pair(n,d,H,W,W0)
X = cell(1,n); T = cell(1,n);
for i=1:n
    z = 0.5*smooth_scene(d,H,W) + 0.5*smooth_scene(d,H,W);
    X{i} = lift(z); T{i} = lift(phi3(z,W0));
end
end

function z = smooth_scene(d,H,W)
k = [1 2 3 2 1]/9; z = zeros(d,H,W);
for c=1:d, n0 = randn(H,W); z(c,:,:) = conv2(n0,k,'same'); end
z = 2.5*z/max(std(z(:)),1e-9);
end

function y = phi3(z,W0)
d = size(z,1); zz = reshape(z,d,[]); y = reshape(0.4*zz + 2*W0*tanh(zz), size(z));
end

function X = lift(z)
t = sqrt(1 + sum(z.^2,1));
X = cat(1,t,z);
end

function st = init_arm(arm, P, seed)
if nargin < 3, seed = 0; end
if seed > 0, rng(seed); end
switch arm
    case 'E-Plain',         st.k = 0.05*rand(3,3);
    case 'E-Rep-LC'
        st.c = 0.025*ones(3,3); st.c(2,2) = 0.30; st.h = 0.025*[1 1]; st.v = 0.025*[1 1]; st.i = 0.30;
    case 'H-Plain-LC'
        st.u = 0.05*rand(3,3); st.b = zeros(3,3);
        st.b(2,1)=0.02*rand; st.b(2,3)=0.02*rand; st.b(1,2)=0.02*rand; st.b(3,2)=0.02*rand;
    case 'H-Rep-Init'
        c = 0.025*ones(3,3); c(2,2) = 0.30;
        st.u = c; st.b = zeros(3,3);
        st.u(2,1)=0.025; st.u(2,3)=0.025; st.u(1,2)=0.025; st.u(3,2)=0.025;
        st.b(2,1)=0.025; st.b(2,3)=0.025; st.b(1,2)=0.025; st.b(3,2)=0.025;
    case {'H-Rep-LC','H-Rep-Common'}
        st.th = struct();
        st.th.theta_c = inv_softplus(0.025*ones(3,3)); st.th.theta_c(2,2) = inv_softplus(0.30);
        if strcmp(arm,'H-Rep-Common')
            st.th.theta_h = -30*ones(1,2); st.th.theta_v = -30*ones(1,2);
        else
            st.th.theta_h = inv_softplus(0.025*[1 1]); st.th.theta_v = inv_softplus(0.025*[1 1]);
        end
        st.th.theta_i = inv_softplus(0.30);
    case 'H-Rep-Duplicate'
        st.th = struct();
        st.th.theta_c = inv_softplus(0.025*ones(3,3)); st.th.theta_c(2,2) = inv_softplus(0.15);
        st.th.theta_c2 = st.th.theta_c; st.th.theta_i = inv_softplus(0.30);
        st.th.theta_h = -30*ones(1,2); st.th.theta_v = -30*ones(1,2);
end
end

function st = train_arm(st, arm, TR, VA, lr, steps, P)
v = pack(st, arm); m = zeros(size(v)); s2 = zeros(size(v)); t = 0;
for it = 1:steps
    idx = randperm(numel(TR.X), P.bs);
    [L, g] = loss_grad(st, arm, TR, idx, P);
    v = v - lr * 0; % keep signature; Adam below
    vprev = pack(st, arm);
    t = t + 1;
    m = 0.9*m + 0.1*g; s2 = 0.999*s2 + 0.001*(g.^2);
    mh = m/(1-0.9^t); sh = s2/(1-0.999^t);
    vnew = vprev - lr * mh ./ (sqrt(sh) + 1e-8);
    st = unpack(st, arm, vnew);
    if mod(it, 150) == 0 && ~isempty(VA)
        vl = eval_loss(st, arm, VA, P);
        if vl > 1e12, error('diverged'); end
    end
end
end

function v = pack(st, arm)
switch arm
    case 'E-Plain', v = st.k(:);
    case 'E-Rep-LC', v = [st.c(:); st.h(:); st.v(:); st.i];
    case {'H-Plain-LC','H-Rep-Init'}
        v = [st.u(:); st.b(2,1); st.b(2,3); st.b(1,2); st.b(3,2)];
    case {'H-Rep-LC','H-Rep-Common'}
        v = [st.th.theta_c(:); st.th.theta_h(:); st.th.theta_v(:); st.th.theta_i];
    case 'H-Rep-Duplicate'
        v = [st.th.theta_c(:); st.th.theta_c2(:); st.th.theta_i];
end
end

function st = unpack(st, arm, v)
switch arm
    case 'E-Plain', st.k = reshape(v(1:9),3,3);
    case 'E-Rep-LC'
        st.c = reshape(v(1:9),3,3); st.h = reshape(v(10:11),1,2);
        st.v = reshape(v(12:13),1,2); st.i = v(14);
    case {'H-Plain-LC','H-Rep-Init'}
        st.u = reshape(v(1:9),3,3); st.b = zeros(3,3);
        st.b(2,1)=v(10); st.b(2,3)=v(11); st.b(1,2)=v(12); st.b(3,2)=v(13);
    case {'H-Rep-LC','H-Rep-Common'}
        st.th.theta_c = reshape(v(1:9),3,3); st.th.theta_h = reshape(v(10:11),1,2);
        st.th.theta_v = reshape(v(12:13),1,2); st.th.theta_i = v(14);
    case 'H-Rep-Duplicate'
        st.th.theta_c = reshape(v(1:9),3,3); st.th.theta_c2 = reshape(v(10:18),3,3); st.th.theta_i = v(19);
end
end

function [Y, kt, ks, S] = fwd_full(st, arm, X)
switch arm
    case 'E-Plain'
        Y = ekern(X, st.k); kt = st.k; ks = zeros(3,3); S = Y;
    case 'E-Rep-LC'
        k = st.c; k(2,2) = k(2,2) + st.i + sum(st.h) + sum(st.v);
        k(2,1) = k(2,1) - st.h(1); k(2,3) = k(2,3) - st.h(2);
        k(1,2) = k(1,2) - st.v(1); k(3,2) = k(3,2) - st.v(2);
        Y = ekern(X, k); kt = k; ks = zeros(3,3); S = Y;
    case {'H-Plain-LC','H-Rep-Init'}
        kt = st.u + st.b; ks = st.u - st.b;
        [Y, S] = lorentz_kernel(X, kt, ks);
    case 'H-Rep-LC'
        co = lc_coefficients(st.th); [kt, ks] = lc_fold(co);
        [Y, S] = lorentz_kernel(X, kt, ks);
    case 'H-Rep-Common'
        c = softplus(st.th.theta_c); a = c; a(2,2) = a(2,2) + softplus(st.th.theta_i);
        kt = a; ks = a; [Y, S] = lorentz_kernel(X, kt, ks);
    case 'H-Rep-Duplicate'
        a = softplus(st.th.theta_c) + softplus(st.th.theta_c2);
        a(2,2) = a(2,2) + softplus(st.th.theta_i);
        kt = a; ks = a; [Y, S] = lorentz_kernel(X, kt, ks);
end
end

function Y = ekern(X, k)
Y = zeros(size(X));
for dy=-1:1, for dx=-1:1
    Y = Y + k(dy+2,dx+2)*replicate_shift(X,dy,dx);
end, end
end

function [Y, S] = lorentz_kernel(X, kt, ks)
T = zeros(1,size(X,2),size(X,3)); Z = zeros(size(X,1)-1,size(X,2),size(X,3));
for dy=-1:1, for dx=-1:1
    N = replicate_shift(X,dy,dx);
    T = T + kt(dy+2,dx+2)*N(1,:,:);
    Z = Z + ks(dy+2,dx+2)*N(2:end,:,:);
end, end
S = cat(1,T,Z);
q = S(1,:,:).^2 - sum(S(2:end,:,:).^2,1);
r = sqrt(q);
Y = S ./ r;
end

function [L, g] = loss_grad(st, arm, TR, idx, P)
L = 0; g = zeros(size(pack(st,arm)));
for b = idx
    X = TR.X{b}; Tt = TR.T{b};
    [Y, kt, ks, S] = fwd_full(st, arm, X);
    r = sqrt(S(1,:,:).^2 - sum(S(2:end,:,:).^2,1));
    gY = zeros(size(Y)); gY(2:end,:,:) = 2*(Y(2:end,:,:)-Tt(2:end,:,:))/numel(idx);
    L = L + mean2((Y(2:end,:,:)-Tt(2:end,:,:)).^2)/numel(idx);
    if any(strcmp(arm,{'H-Plain-LC','H-Rep-LC','H-Rep-Init','H-Rep-Common','H-Rep-Duplicate'}))
        dotY = sum(gY.*S,1);
        JS = S; JS(2:end,:,:) = -JS(2:end,:,:);
        gS = gY./r - dotY.*JS./(r.^3);
        gkt = zeros(3,3); gks = zeros(3,3);
        for dy=-1:1, for dx=-1:1
            N = replicate_shift(X,dy,dx);
            gkt(dy+2,dx+2) = sum(gS(:).*N(:));
        end, end
        ga = gkt + gks; gb = gkt - gks;
        switch arm
            case 'H-Plain-LC'
                gu = ga; gbc = [gb(2,1) gb(2,3) gb(1,2) gb(3,2)];
                g = [gu(:); gbc(:)];
            case 'H-Rep-Init'
                gu = ga; gbc = [gb(2,1) gb(2,3) gb(1,2) gb(3,2)];
                g = [gu(:); gbc(:)];
            case 'H-Rep-LC'
                gth.theta_c = ga .* softplus_prime(st.th.theta_c);
                gth.theta_h = ([ga(2,2) ga(2,2)] + [gb(2,1) gb(2,3)]) .* softplus_prime(st.th.theta_h);
                gth.theta_v = ([ga(2,2) ga(2,2)] + [gb(1,2) gb(3,2)]) .* softplus_prime(st.th.theta_v);
                gth.theta_i = ga(2,2) * softplus_prime(st.th.theta_i);
                g = [gth.theta_c(:); gth.theta_h(:); gth.theta_v(:); gth.theta_i];
            case 'H-Rep-Common'
                gth.theta_c = ga .* softplus_prime(st.th.theta_c);
                gth.theta_i = ga(2,2) * softplus_prime(st.th.theta_i);
                g = [gth.theta_c(:); 0; 0; 0; 0; gth.theta_i]; % h,v fixed
            case 'H-Rep-Duplicate'
                g1 = ga .* softplus_prime(st.th.theta_c);
                g2 = ga .* softplus_prime(st.th.theta_c2);
                gi = ga(2,2) * softplus_prime(st.th.theta_i);
                g = [g1(:); g2(:); gi];
        end
    else
        % Euclidean: dL/dk_delta = sum_p gY . N (zero t row anyway)
        gk = zeros(3,3);
        for dy=-1:1, for dx=-1:1
            N = replicate_shift(X,dy,dx);
            gk(dy+2,dx+2) = sum(gY(:).*N(:));
        end, end
        switch arm
            case 'E-Plain', g = gk(:);
            case 'E-Rep-LC'
                % k_0 = c_0 + i + sum b ; k_d = c_d - b_d
                gc = gk; gi = gk(2,2);
                gh = [gk(2,2) gk(2,2)] - [gk(2,1) gk(2,3)];
                gv = [gk(2,2) gk(2,2)] - [gk(1,2) gk(3,2)];
                g = [gc(:); gh(:); gv(:); gi];
        end
    end
end
end

function L = eval_loss(st, arm, S, P) %#ok<INUSD>
L = 0;
for b = 1:numel(S.X)
    Y = fwd_full(st, arm, S.X{b});
    L = L + mean2((Y(2:end,:,:)-S.T{b}(2:end,:,:)).^2);
end
L = L / numel(S.X);
end

function m = eval_arm(st, arm, TE, IP, P, TR)
m.test_mse = eval_loss(st, arm, TE, P);
noop = 0;
for b=1:numel(TE.X), noop = noop + mean2((TE.X{b}(2:end,:,:)-TE.T{b}(2:end,:,:)).^2); end
noop = noop/numel(TE.X);
m.avoid = m.test_mse / noop;
if ~isempty(IP) && isfield(IP,'X')
    mi = eval_loss(st, arm, IP, P);
    no = 0;
    for b=1:numel(IP.X), no = no + mean2((IP.X{b}(2:end,:,:)-IP.T{b}(2:end,:,:)).^2); end
    no = no/numel(IP.X);
    m.interp = (no - mi)/no;
else
    m.interp = NaN;
end
m.train_mse = eval_loss(st, arm, TR, P);
m.general = (m.test_mse - m.train_mse) / max(m.train_mse, 1e-30);
m.qerr = 0; if ~isreal(m.test_mse), m.qerr = 1; end
end

function y = softplus(x), y = log1p(exp(-abs(x))) + max(x,0); end
function y = softplus_prime(x), y = 1./(1+exp(-x)); end
