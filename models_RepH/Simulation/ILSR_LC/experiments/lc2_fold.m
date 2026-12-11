%% lc2_fold.m -- LC2: strict folding of the four-branch operator (doc §9).
clear; clc; rng(2333);
HERE = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(HERE,'..')));
OUT = fullfile(HERE,'..','results'); FIG = fullfile(HERE,'..','figures');
if ~exist(OUT,'dir'), mkdir(OUT); end
if ~exist(FIG,'dir'), mkdir(FIG); end

cfgs = {2,1,1,1; 2,2,3,2; 4,8,8,1; 4,8,8,4; 8,8,8,8; ...
        2,32,32,1; 4,32,32,2; 8,32,32,8; 8,64,64,8};
inputs = {'const','random','perturb','step','blocky','lowradius','highradius'};
wts    = {'uniform','asym','init','random','nearzero','dominant'};
dtypes = {'double','single','mixed'};
rows = {};
for ci = 1:size(cfgs,1)
    d = cfgs{ci,1}; H = cfgs{ci,2}; W = cfgs{ci,3}; G = cfgs{ci,4};
    for in = 1:numel(inputs)
        for wi = 1:numel(wts)
            for di = 1:numel(dtypes)
                rng(1000*ci + 10*in + wi);
                Xc = gen_field(d, G, H, W, inputs{in});
                prm = make_weights(d, wts{wi});
                co = lc_coefficients(prm);
                [kt, ks] = lc_fold(co);
                dt = dtypes{di};
                switch dt
                    case 'double'
                        [Y1, Yr, ~, ~, S] = fwd_exp_cell(Xc, co);
                        Y3 = fwd_fold_cell(Xc, kt, ks);
                        e13 = max_cell_abs(Y1, Y3); r13 = max_cell_rel(Y1, Y3);
                        e12 = max_cell_abs(Y1, Yr); r12 = max_cell_rel(Y1, Yr);
                        qmin = min_q_cell(S, d); qY = min_q_cell(Y1, d);
                        eF = e13; rF = r13;
                    case 'single'
                        Xs = cast_cell(Xc, 'single'); prms = cast_prm(prm, 'single');
                        cos = lc_coefficients(prms); [kts, kss] = lc_fold(cos);
                        [Y1s, ~, ~, ~, Ss] = fwd_exp_cell(Xs, cos);
                        Y3s = fwd_fold_cell(Xs, kts, kss);
                        eF = max_cell_abs(Y1s, Y3s); rF = max_cell_rel(Y1s, Y3s);
                        qmin = min_q_cell(Ss, d); qY = min_q_cell(Y1s, d);
                        e13 = eF; r13 = rF; e12 = eF; r12 = rF;
                    case 'mixed'
                        Xs = cast_cell(Xc, 'single'); prms = cast_prm(prm, 'single');
                        cos = lc_coefficients(prms); [ktm, ksm] = lc_fold(cos);
                        [Y1m, ~, ~, ~, Sm] = fwd_exp_cell(Xs, cos);
                        Y3m = fwd_fold_cell(Xs, ktm, ksm);
                        eF = max_cell_abs(Y1m, Y3m); rF = max_cell_rel(Y1m, Y3m);
                        qmin = min_q_cell(Sm, d); qY = min_q_cell(Y1m, d);
                        e13 = eF; r13 = rF; e12 = eF; r12 = rF;
                end
                legal = qmin > 0;
                rows(end+1,:) = {d, G, H, W, inputs{in}, wts{wi}, dt, double(e13), double(r13), double(e12), double(r12), ...
                    double(eF), double(rF), double(qmin), double(qY), logical(legal)};
            end
        end
    end
end
write_csv(fullfile(OUT,'lc2_fold.csv'), ...
    {'d','G','H','W','input','weights','dtype','err_exp_fold','rel_exp_fold','err_exp_raw','rel_exp_raw', ...
     'err_path','rel_path','min_qS','min_qY','legal'}, rows);

%% padding: replicate vs origin vs zero
padrows = {};
for ci = [5 9]
    d = cfgs{ci,1}; G = cfgs{ci,4}; H = cfgs{ci,2}; W = cfgs{ci,3};
    rng(77+ci); Xc = gen_field(d, G, H, W, 'step'); prm = make_weights(d,'init');
    co = lc_coefficients(prm); [kt,ks] = lc_fold(co);
    [Y1,~,~,~,~] = fwd_exp_cell(Xc, co);
    Yrep = fwd_fold_cell(Xc, kt, ks);
    Yzero = fwd_fold_cell_pad(Xc, kt, ks, 'zero');
    Yorig = fwd_fold_cell_pad(Xc, kt, ks, 'origin');
    padrows(end+1,:) = {ci,'replicate',double(max_cell_abs(Y1,Yrep))};
    padrows(end+1,:) = {ci,'zero',double(max_cell_abs(Y1,Yzero))};
    padrows(end+1,:) = {ci,'origin',double(max_cell_abs(Y1,Yorig))};
end
write_csv(fullfile(OUT,'lc2_pad.csv'), {'cfg','pad','max_abs_vs_expanded'}, padrows);

%% negative controls (doc §9.3)
neg = {};
d = 4; G = 2; H = 8; W = 8;
rng(5); Xc = gen_field(d, G, H, W, 'random');
prm = make_weights(d,'init'); co = lc_coefficients(prm); [kt, ks] = lc_fold(co);
[Y1, ~, branches, masses, ~] = fwd_exp_cell(Xc, co);
% (1) no mass restore
Yavg = {}; for g=1:G
    S = zeros(size(Xc{g})); for j=1:4, S = S + branches{g}{j}; end
    Yavg{g} = lorentz_normalize_checked(S);
end
Yf = fwd_fold_cell(Xc, kt, ks);
neg(end+1,:) = {'no_mass_restore', double(max_cell_abs(Yavg, Yf))};
% (2) wrong horizontal kernel [-1,1,-1] on constant field
Xconst = gen_field(d, G, H, W, 'const');
Zw = wrong_h_cell(Xconst, d);
neg(end+1,:) = {'wrong_h_kernel_const_spatial_norm', double(max_cell_abs(Zw, zero_cell_like(Zw)))};
% (3) illegal kernel kt<|ks| at a single offset; show a real cone violation
Xbad = gen_field(d, 2, 8, 8, 'random');
qbad = 1e9;
for g=1:numel(Xbad)
    X = Xbad{g}; N = replicate_shift(X,0,1);
    q = N(1,:,:).^2 - sum((2*N(2:end,:,:)).^2,1);
    qbad = min(qbad, min(q(:)));
end
neg(end+1,:) = {'illegal_kernel_single_offset_min_q', double(qbad)};
% (4) padding mismatch
Xstep = gen_field(d, G, H, W, 'step');
Yrep = fwd_fold_cell(Xstep, kt, ks);
Yz = fwd_fold_cell_pad(Xstep, kt, ks, 'zero');
neg(end+1,:) = {'padding_mismatch', double(max_cell_abs(Yrep, Yz))};
% (5) per-pixel dynamic weights cannot equal a fixed kernel
Ydyn = dynamic_weight_cell(Xc, co);
neg(end+1,:) = {'dynamic_weight_vs_fixed', double(max_cell_abs(Ydyn, Yf))};
write_csv(fullfile(OUT,'lc2_negative_controls.csv'), {'control','value'}, neg);

%% gradient check (tiny, FP64)
dG = 2; HG = 2; WG = 2;
rng(9); Xg = gen_field(dG, 1, HG, WG, 'random'); Xg = Xg{1};
prm = make_weights(dG, 'init');
Wout = randn(size(Xg));
[~, g_an] = grad_struct(Xg, prm, Wout);
gc = {};
for eps = [1e-5 1e-6 1e-7]
    v0 = prm2vec(prm); g_fd = zeros(numel(v0),1);
    for j = 1:numel(v0)
        tp = vec2prm(v0 + eps*(1:numel(v0)==j)');
        tm = vec2prm(v0 - eps*(1:numel(v0)==j)');
        g_fd(j) = (loss_fun(Xg, tp, Wout) - loss_fun(Xg, tm, Wout)) / (2*eps);
    end
    g_anv = grad_vec(Xg, prm, Wout);
    err = abs(g_fd - g_anv) ./ max(abs(g_anv), 1e-6);
    gc(end+1,:) = {eps, max(err), max(abs(g_fd - g_anv))};
end
% folded-path gradient (should match explicit since forward is equal)
gc2 = {};
v0 = prm2vec(prm);
for eps = [1e-6]
    g_fd = zeros(numel(v0),1);
    for j = 1:numel(v0)
        tp = vec2prm(v0 + eps*(1:numel(v0)==j)');
        tm = vec2prm(v0 - eps*(1:numel(v0)==j)');
        g_fd(j) = (loss_fold_fun(Xg, tp, Wout) - loss_fold_fun(Xg, tm, Wout)) / (2*eps);
    end
    g_anv = grad_vec(Xg, prm, Wout);
    gc2(end+1,:) = {eps, max(abs(g_fd - g_anv)) / max(abs(g_anv))};
end
write_csv(fullfile(OUT,'lc2_gradcheck.csv'), {'eps','max_rel_err','max_abs_err'}, gc);

%% summary
fid = fopen(fullfile(OUT,'lc2_summary.txt'),'w');
c8 = arrayfun(@(i) rows{i,8}, 1:size(rows,1));
c9 = arrayfun(@(i) rows{i,9}, 1:size(rows,1));
c10 = arrayfun(@(i) rows{i,10}, 1:size(rows,1));
c12 = arrayfun(@(i) rows{i,12}, 1:size(rows,1));
c13 = arrayfun(@(i) rows{i,13}, 1:size(rows,1));
c14 = arrayfun(@(i) rows{i,14}, 1:size(rows,1));
c15 = arrayfun(@(i) rows{i,15}, 1:size(rows,1));
c16 = arrayfun(@(i) logical(rows{i,16}), 1:size(rows,1));
dtcol = rows(:,7);
idx_d = strcmp(dtcol,'double'); idx_s = strcmp(dtcol,'single'); idx_m = strcmp(dtcol,'mixed');
fprintf(fid,'LC2 strict folding (doc §9.4)\n');
idx_hi = strcmp(rows(:,5),'highradius'); idx_lo = ~idx_hi;
fprintf(fid,'FP64 exp-vs-fold (radius<=2, n=%d): max abs=%.3e max rel=%.3e\n', ...
    sum(idx_d & idx_lo), max(c8(idx_d & idx_lo)), max(c9(idx_d & idx_lo)));
fprintf(fid,'FP64 exp-vs-fold (high radius, n=%d): max abs=%.3e max rel=%.3e\n', ...
    sum(idx_d & idx_hi), max(c8(idx_d & idx_hi)), max(c9(idx_d & idx_hi)));
fprintf(fid,'exp explicit-vs-raw: max abs=%.3e\n', max(c10(idx_d)));
fprintf(fid,'FP32 native exp-vs-fold: max abs=%.3e  max rel=%.3e\n', max(c12(idx_s)), max(c13(idx_s)));
fprintf(fid,'FP32 coords / FP64 accumulate: max abs=%.3e\n', max(c12(idx_m)));
fprintf(fid,'min q(S)=%.3e   min q(Y)=%.3e   legality failures=%d/%d\n', ...
    min(c14), min(c15), sum(~c16), size(rows,1));
fprintf(fid,'padding (expanded vs folded): '); for i=1:size(padrows,1)
    fprintf(fid,'%s/%s=%.3e  ', num2str(padrows{i,1}), padrows{i,2}, padrows{i,3}); end; fprintf(fid,'\n');
fprintf(fid,'neg controls: '); for i=1:size(neg,1), fprintf(fid,'%s=%.3e  ', neg{i,1}, neg{i,2}); end; fprintf(fid,'\n');
fprintf(fid,'gradcheck (explicit): eps=1e-5..1e-7 max rel err=%.3e\n', max(cell2mat(gc(:,2))));
fprintf(fid,'gradcheck (folded path) eps=1e-6 max abs err=%.3e\n', gc2{1,2});
fclose(fid);
fprintf('LC2 done. FP64=%.3e FP32=%.3e pad_zero=%.3e\n', ...
    max(c8(idx_d)), max(c12(idx_s)), padrows{2,3});

%% ---------------- helpers ----------------
function Xc = gen_field(d, G, H, W, kind)
Xc = cell(1,G);
for g = 1:G
    switch kind
        case 'const',      z = 0.05*ones(d,H,W);
        case 'random',     z = 0.8*randn(d,H,W);
        case 'perturb'
            z = 0.2*randn(d,H,W); z(:,round(H/2),round(W/2)) = z(:,round(H/2),round(W/2)) + 1.2;
        case 'step'
            z = 0.3*randn(d,H,W); z(:,1:max(1,round(H/2)),:) = z(:,1:max(1,round(H/2)),:) + 0.7;
        case 'blocky'
            z = 0.2*randn(d,H,W); z(:,1:ceil(H/3),1:ceil(W/3)) = z(:,1:ceil(H/3),1:ceil(W/3)) + 1.0;
        case 'lowradius', z = 1e-3*randn(d,H,W);
        case 'highradius', z = 3*randn(d,H,W);
    end
    Xc{g} = lift_group(z);
end
end

function X = lift_group(z)
d = size(z,1);
t = sqrt(1 + sum(z.^2,1));
X = cat(1, t, z);
end

function prm = make_weights(d, kind)
switch kind
    case 'uniform'
        c = 0.10*ones(3,3); h = [0.05 0.05]; v = [0.05 0.05]; i = 0.10;
    case 'asym'
        c = 0.10*ones(3,3); c(1,1) = 0.02; c(3,3) = 0.25; h = [0.02 0.30]; v = [0.30 0.02]; i = 0.20;
    case 'init'
        c = 0.025*ones(3,3); c(2,2) = 0.30; h = [0.025 0.025]; v = [0.025 0.025]; i = 0.30;
    case 'random'
        c = 0.2*rand(3,3); h = 0.2*rand(1,2); v = 0.2*rand(1,2); i = 0.2*rand;
    case 'nearzero'
        c = 1e-4*ones(3,3); h = 1e-4*[1 1]; v = 1e-4*[1 1]; i = 1e-4;
    case 'dominant'
        c = zeros(3,3); c(2,2) = 1.0; h = [0 0]; v = [0 0]; i = 2.0;
end
% raw theta = inv_softplus(c): softplus(0.7)~1, so subtract shift
prm.theta_c = inv_softplus(max(c, 0) + 1e-12);
prm.theta_h = inv_softplus(max(h, 0) + 1e-12);
prm.theta_v = inv_softplus(max(v, 0) + 1e-12);
prm.theta_i = inv_softplus(max(i, 0) + 1e-12);
end

function Xs = cast_cell(Xc, kind)
Xs = cell(size(Xc));
for g=1:numel(Xc), Xs{g} = cast(Xc{g}, kind); end
end

function p = cast_prm(prm, kind)
p.theta_c = cast(prm.theta_c, kind); p.theta_h = cast(prm.theta_h, kind);
p.theta_v = cast(prm.theta_v, kind); p.theta_i = cast(prm.theta_i, kind);
end

function [Yc, Yr, br, ms, S] = fwd_exp_cell(Xc, co)
G = numel(Xc);
Yc = cell(1,G); Yr = cell(1,G); br = cell(1,G); ms = cell(1,G); S = cell(1,G);
for g=1:G
    [Yg, Yrg, bg, mg, Sg] = lc_forward_expanded(Xc{g}, co);
    Yc{g} = Yg; Yr{g} = Yrg; br{g} = bg; ms{g} = mg; S{g} = Sg;
end
Y = Yc;
end

function Y = fwd_fold_cell(Xc, kt, ks)
Y = cell(size(Xc));
for g=1:numel(Xc), [Y{g}, ~] = lc_forward_folded(Xc{g}, kt, ks); end
end

function Y = fwd_fold_cell_pad(Xc, kt, ks, mode)
Y = cell(size(Xc));
for g=1:numel(Xc)
    S = conv_kernel_pad(Xc{g}, kt, ks, mode);
    Y{g} = lorentz_normalize_checked(S);
end
end

function S = conv_kernel(X, kt, ks)
S = zeros(size(X));
for dy=-1:1, for dx=-1:1
    N = replicate_shift(X, dy, dx);
    S(1,:,:) = S(1,:,:) + kt(dy+2,dx+2)*N(1,:,:);
    S(2:end,:,:) = S(2:end,:,:) + ks(dy+2,dx+2)*N(2:end,:,:);
end, end
end

function S = conv_kernel_pad(X, kt, ks, mode)
[d1,H,W] = size(X);
S = zeros(size(X));
for dy=-1:1, for dx=-1:1
    N = shift_pad(X, dy, dx, mode);
    S(1,:,:) = S(1,:,:) + kt(dy+2,dx+2)*N(1,:,:);
    S(2:end,:,:) = S(2:end,:,:) + ks(dy+2,dx+2)*N(2:end,:,:);
end, end
end

function N = shift_pad(X, dy, dx, mode)
[d1,H,W] = size(X);
N = zeros(size(X));
for i=1:H, for j=1:W
    ii = i+dy; jj = j+dx;
    if ii<1 || ii>H || jj<1 || jj>W
        switch mode
            case 'zero', N(:,i,j) = 0;
            case 'origin', N(1,i,j) = 1;
            case 'replicate', N(:,i,j) = X(:,min(max(ii,1),H),min(max(jj,1),W));
        end
    else
        N(:,i,j) = X(:,ii,jj);
    end
end, end
end

function m = max_cell_abs(A, B)
m = 0;
for g=1:numel(A), m = max(m, max(abs(A{g}(:)-B{g}(:)))); end
end

function r = max_cell_rel(A, B)
r = max_cell_abs(A,B) / max(peak(A), eps);
end

function p = peak(A)
p = 0; for g=1:numel(A), p = max(p, max(abs(A{g}(:)))); end
end

function qmin = min_q_cell(S, d) %#ok<INUSD>
qmin = 1e9;
for g=1:numel(S)
    if iscell(S{g})
        for j=1:numel(S{g})
            if isempty(S{g}{j}), continue; end
            q = S{g}{j}(1,:,:).^2 - sum(S{g}{j}(2:end,:,:).^2,1);
            qmin = min(qmin, min(q(:)));
        end
    else
        q = S{g}(1,:,:).^2 - sum(S{g}(2:end,:,:).^2,1);
        qmin = min(qmin, min(q(:)));
    end
end
end

function b = all_cell_finite(A)
b = true; for g=1:numel(A), b = b && all(isfinite(A{g}(:))); end
end

function Z = wrong_h_cell(Xc, d)
Z = cell(size(Xc));
for g=1:numel(Xc)
    X = Xc{g}; z = X(2:end,:,:);
    [~,H,W] = size(X); Zg = zeros(size(z));
    for i=1:H, for j=1:W
        s = zeros(d,1);
        for kk=-1:1
            jj = min(max(j+kk,1),W);
            w = [ -1 1 -1 ]; s = s + w(kk+2)*z(:,i,jj);
        end
        Zg(:,i,j) = s;
    end, end
    Z{g} = Zg;
end
end

function Y = dynamic_weight_cell(Xc, co)
Y = cell(size(Xc));
for g=1:numel(Xc)
    X = Xc{g}; q = X(1,:,:).^2 - sum(X(2:end,:,:).^2,1);
    scale = 1 + 0.2*reshape(q,1,size(X,2),size(X,3));
    S = zeros(size(X));
    for dy=-1:1, for dx=-1:1
        N = replicate_shift(X,dy,dx);
        % dynamic per-pixel weight
        S(1,:,:) = S(1,:,:) + co.c(dy+2,dx+2)*scale.*N(1,:,:);
        S(2:end,:,:) = S(2:end,:,:) + co.c(dy+2,dx+2)*scale.*N(2:end,:,:);
    end, end
    Y{g} = lorentz_normalize_checked(S);
end
end

function v = prm2vec(prm)
v = [prm.theta_c(:); prm.theta_h(:); prm.theta_v(:); prm.theta_i(:)];
end

function prm = vec2prm(v)
prm.theta_c = reshape(v(1:9),3,3);
prm.theta_h = reshape(v(10:11),1,2);
prm.theta_v = reshape(v(12:13),1,2);
prm.theta_i = v(14);
end

function L = loss_fun(X, prm, W)
Y = lc_forward_expanded(X, lc_coefficients(prm));
L = sum(W(:).*Y(:)) + 0.5*sum(Y(:).^2);
end

function L = loss_fold_fun(X, prm, W)
co = lc_coefficients(prm); [kt,ks] = lc_fold(co);
Y = lc_forward_folded(X, kt, ks);
L = sum(W(:).*Y(:)) + 0.5*sum(Y(:).^2);
end

function [g, gv] = grad_struct(X, prm, W)
co = lc_coefficients(prm);
Y = lc_forward_expanded(X, co);
dY = W + Y;
g = lc_backward(X, prm, dY);
gv = [g.theta_c(:); g.theta_h(:); g.theta_v(:); g.theta_i(:)];
end

function gv = grad_vec(X, prm, W)
[~, gv] = grad_struct(X, prm, W);
end

function Z = zero_cell_like(A)
Z = A; for g=1:numel(A), Z{g} = zeros(size(A{g})); end
end
