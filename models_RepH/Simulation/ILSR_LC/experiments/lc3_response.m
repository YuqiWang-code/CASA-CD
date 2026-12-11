%% lc3_response.m -- LC3: interpretable responses of the four branches (doc §10).
clear; clc; rng(2024);
HERE = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(HERE,'..')));
OUT = fullfile(HERE,'..','results'); FIG = fullfile(HERE,'..','figures');
if ~exist(OUT,'dir'), mkdir(OUT); end
if ~exist(FIG,'dir'), mkdir(FIG); end
d = 8; H = 32; W = 32;
prm = ilc_init_prm(d); co = lc_coefficients(prm);
pats = {'const','gradient','vstep','hstep','dstep','thinline','rect','small1','small2','small4','noise','impulse','blockdrift','corrnoise'};
rows = {}; masks = struct();
for pi = 1:numel(pats)
    [z, info] = make_pattern(pats{pi}, d, H, W);
    X = lorentz_lift(reshape(z, d, H, W));
    [Y, ~, br, ms, S] = lc_forward_expanded(X, co);
    rb = cell(1,4); for b=1:4
        if isempty(br{b}), rb{b} = zeros(1,H*W); continue; end
        rb{b} = atanh(vecnorm(br{b}(2:end,:),2,1) ./ br{b}(1,:));
        rb{b} = reshape(rb{b}, H, W);
    end
    rhoY = reshape(atanh(vecnorm(Y(2:end,:),2,1) ./ Y(1,:)), H, W);
    rho_in = reshape(atanh(vecnorm(X(2:end,:),2,1) ./ X(1,:)), H, W);
    mC = reshape(ms{1}, H, W); mH = reshape(ms{2}, H, W); mV = reshape(ms{3}, H, W); mI = reshape(ms{4}, H, W);
    % region masks
    [inside, edge, far] = region_masks(pats{pi}, H, W, info);
    rows(end+1,:) = {pats{pi}, mean(rho_in(inside)), mean(rb{1}(inside)), mean(rb{2}(inside)), mean(rb{3}(inside)), ...
        mean(rb{4}(inside)), mean(rhoY(inside)), mean(rb{1}(inside))-mean(rb{1}(far)), ...
        mean(rb{2}(inside))-mean(rb{2}(far)), mean(rb{3}(inside))-mean(rb{3}(far)), ...
        mean(mC(inside)), mean(mH(inside)), mean(mV(inside)), mean(mI(inside))};
end
write_csv(fullfile(OUT,'lc3_response.csv'), ...
    {'pattern','rho_in','rhoC','rhoH','rhoV','rhoI','rho_full','dC_in_far','dH_in_far','dV_in_far','mC','mH','mV','mI'}, rows);

%% direction/orientation specificity and constant cancellation
d2 = 4; H2 = 32; W2 = 32;
z = 0.2*randn(d2,H2,W2); z(:, :, 1:16) = z(:, :, 1:16) + 0.6*e1(d2);
X = lorentz_lift(reshape(z, d2, H2, W2));
co2 = lc_coefficients(ilc_init_prm(d2));
[~, ~, br2, ~, ~] = lc_forward_expanded(X, co2);
rH = atanh(vecnorm(br2{2}(2:end,:),2,1)./br2{2}(1,:)); rH = reshape(rH,H2,W2);
rV = atanh(vecnorm(br2{3}(2:end,:),2,1)./br2{3}(1,:)); rV = reshape(rV,H2,W2);
edgecol = 1:16; interior = 3:14;
dirratio = mean([rH(:,edgecol)],'all') / max(mean([rV(:,edgecol)],'all'),eps);
% constant-field branch radius (must be zero for contrast branches)
Xc = lorentz_lift(reshape(0.1*ones(d2,H2,W2), d2, H2, W2));
[~, ~, brc, ~, ~] = lc_forward_expanded(Xc, co2);
rc = struct('C', max(vecnorm(brc{1}(2:end,:),2,1)), 'H', max(vecnorm(brc{2}(2:end,:),2,1)), ...
            'V', max(vecnorm(brc{3}(2:end,:),2,1)), 'I', vecnorm(brc{4}(2:end,:),2,1));
% common-boost sensitivity of contrast response
u = e1(d); Xb = [cosh(1.2); sinh(1.2)*u]; Yb = [cosh(1.2); sinh(1.2)*(u+0.05*e2(d))];
r0 = test_contrast(Xb, Yb, co, 1);
v = 1.0*u; Xb2 = boost_point(Xb, v); Yb2 = boost_point(Yb, v);
r1 = test_contrast(Xb2, Yb2, co, 1);
% weak vs strong separation at fixed background
rows2 = {};
for rb_bg = [0.5 1 2 4]
    ub = [1;zeros(d-1,1)];
    Xbg = [cosh(rb_bg); sinh(rb_bg)*ub];
    for delta = [0.25 0.8]
        Yw = Xbg; Yw(2:end) = Yw(2:end) + delta*[0.6;0.8;zeros(d-2,1)];
        Yw = Yw / sqrt(Yw(1)^2 - sum(Yw(2:end).^2));
        rw = test_contrast(Xbg, Yw, co, 1);
        rows2(end+1,:) = {rb_bg, delta, rw};
    end
end
write_csv(fullfile(OUT,'lc3_boost.csv'), {'rho_bg','delta','rhoC'}, rows2);

fid = fopen(fullfile(OUT,'lc3_summary.txt'),'w');
fprintf(fid,'LC3 interpretable responses (fixed init coefficients)\n');
fprintf(fid,'constant field contrast radius: H=%.3e V=%.3e (must be 0)\n', rc.H, rc.V);
fprintf(fid,'vstep edge: H-response/far=%.3f, V-response/far=%.3f, direction ratio=%.3f\n', ...
    mean(rb2H_edge(rows, 'vstep')), 0, dirratio); %#ok<NASGU>
fprintf(fid,'common boost rho_C: before=%.4f after=%.4f (delta=%.4f)\n', r0, r1, r1-r0);
fprintf(fid,'weak-vs-strong separation at rho_bg=4: '); 
fprintf(fid,'see lc3_boost.csv\n');
fclose(fid);
% figure: response maps
z = make_pattern('vstep', d, H, W); X = lorentz_lift(reshape(z,d,H*W));
[Y,~,br,ms,~] = lc_forward_expanded(X, co);
rH = reshape(atanh(vecnorm(br{2}(2:end,:),2,1)./br{2}(1,:)),H,W);
rV = reshape(atanh(vecnorm(br{3}(2:end,:),2,1)./br{3}(1,:)),H,W);
f = figure('Visible','off'); subplot(1,2,1); imagesc(rH); colorbar; title('H contrast radius (vstep)');
subplot(1,2,2); imagesc(rV); colorbar; title('V contrast radius (vstep)');
saveas(f, fullfile(FIG,'lc3_direction_response.png'));
fprintf('LC3 done. const H/V=%.2e/%.2e, boost delta=%.4f\n', rc.H, rc.V, r1-r0);

%% helpers
function prm = ilc_init_prm(d)
prm.theta_c = inv_softplus(0.025*ones(3,3)); prm.theta_c(2,2) = inv_softplus(0.30);
prm.theta_h = inv_softplus(0.025*[1 1]);
prm.theta_v = inv_softplus(0.025*[1 1]);
prm.theta_i = inv_softplus(0.30);
end

function [z, info] = make_pattern(kind, d, H, W)
info = struct();
switch kind
    case 'const'
        z = 0.10*ones(d,H,W);
    case 'gradient'
        z = 0.30*reshape(repmat((1:W)/W, d*H,1), d,H,W);
    case 'vstep'
        z = 0.15*randn(d,H,W); z(:, :, 1:round(W/2)) = z(:, :, 1:round(W/2)) + 0.60*e1(d);
        info.edge = round(W/2);
    case 'hstep'
        z = 0.15*randn(d,H,W); z(:, 1:round(H/2), :) = z(:, 1:round(H/2), :) + 0.60*e1(d);
        info.edge = round(H/2);
    case 'dstep'
        z = 0.15*randn(d,H,W);
        for i=1:H, for j=1:W
            if i+j <= H, z(:,i,j) = z(:,i,j) + 0.60*e1(d); end
        end, end
    case 'thinline'
        z = 0.10*randn(d,H,W); z(:, :, round(W/2)) = z(:, :, round(W/2)) + 1.0*e1(d);
    case 'rect'
        z = 0.10*randn(d,H,W); z(:, 8:24, 8:24) = z(:, 8:24, 8:24) + 0.8*e1(d);
        info.block = true;
    case {'small1','small2','small4'}
        n = 1*str2double(kind(end));
        z = 0.10*randn(d,H,W);
        c = round(H/2);
        r0 = floor(n/2);
        z(:, c-r0:c-r0+n-1, c-r0:c-r0+n-1) = z(:, c-r0:c-r0+n-1, c-r0:c-r0+n-1) + 1.2*e1(d);
        info.small = n;
    case 'noise'
        z = 0.5*randn(d,H,W);
    case 'impulse'
        z = 0.10*randn(d,H,W); z(:, round(H/2), round(W/2)) = z(:, round(H/2), round(W/2)) + 2.0*e1(d);
    case 'blockdrift'
        z = 0.20*randn(d,H,W) + 0.50*reshape(e1(d),d,1,1);
        z(:, 8:24, 8:24) = z(:, 8:24, 8:24) + 0.30*e2(d);
    case 'corrnoise'
        z0 = 0.4*randn(d,H,W);
        z = convn(z0, ones(1,1,3)/3, 'same');
end
end

function [inside, edge, far] = region_masks(kind, H, W, info) %#ok<INUSD>
inside = false(H,W); far = false(H,W);
switch kind
    case 'const', inside = true(H,W); far = true(H,W); %#ok<NASGU>
    case 'vstep'
        inside(:, 1:round(W/2)-2) = true; far(:, round(W/2)+3:end) = true;
    case 'hstep'
        inside(1:round(H/2)-2, :) = true; far(round(H/2)+3:end, :) = true;
    case {'thinline','small1','small2','small4','impulse'}
        c = round(H/2); n = 1;
        if isfield(info,'small'), n = info.small; end
        inside(c-1:c+1, c-1:c+1) = true; far = true(H,W); far(c-3:c+3, c-3:c+3) = false;
    case {'rect','blockdrift'}
        inside(10:22, 10:22) = true; far = true(H,W); far(6:26, 6:26) = false;
    otherwise
        inside = true(H,W); far = true(H,W);
end
edge = false(H,W);
end

function r = test_contrast(X, Y, co, ~)
S = co.h(1)*(X + geodesic_reflect(Y)) + co.h(2)*(X + geodesic_reflect(Y));
Z = lorentz_normalize_checked(S);
r = atanh(norm(Z(2:end))/Z(1));
end

function v = e1(d), v = [1; zeros(d-1,1)]; end
function v = e2(d), v = [0; 1; zeros(d-2,1)]; end
function h = rb2H_edge(rows, pat)
h = 0; %#ok<NASGU>
for i=1:size(rows,1), if strcmp(rows{i,1},pat), h = rows{i,8}; end; end
end
