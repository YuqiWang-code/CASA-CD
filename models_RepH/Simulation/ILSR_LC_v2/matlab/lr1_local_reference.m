%% lr1_local_reference.m -- LR1: local reference transform and pair property.
%  Grid: d in {2,4,8,16,32}; background radii in {0.1,0.5,1,2,4,6};
%  geodesic distances r in {0.01,0.05,0.1,0.25,0.5,1.0}; 5 random directions.
%  Checks (FP64 and FP32): orthogonality of B_mu, B_mu(mu)=O, hyperboloid
%  residual, distance preservation, inverse roundtrip, pair property
%  rho_local = r/2, and the cone margin q/t^2.
clear; clc; close all;
HERE = fileparts(mfilename('fullpath'));
addpath(HERE);
H = core_local();
OUT = fullfile(HERE, '..', 'results');
FIG = fullfile(HERE, '..', 'figures');
if ~exist(OUT, 'dir'), mkdir(OUT); end
if ~exist(FIG, 'dir'), mkdir(FIG); end
rng(20261211, 'twister');

ds    = [2 4 8 16 32];
radii = [0.1 0.5 1 2 4 6];
rs    = [0.01 0.05 0.1 0.25 0.5 1.0];
ndir  = 5;

check_rows = {};
pair_rows  = {};
pair_rho   = nan(numel(ds), numel(radii), numel(rs));
pair_err   = nan(numel(ds), numel(radii), numel(rs));
per_d      = nan(numel(ds), 6);   % orth, bmu0, hyper, dist, inv, pair
per_d32    = nan(numel(ds), 6);   % same checks in FP32
per_rad64  = zeros(numel(radii), 1);
per_rad32  = zeros(numel(radii), 1);
marg_all   = inf;
marg_all32 = inf;
marg_where = '';

for di = 1:numel(ds)
    d = ds(di);
    J = diag([1, -ones(1, d)]);
    J32 = single(J);
    for ri = 1:numel(radii)
        rad = radii(ri);
        e = randn(d, 1);
        e = e / norm(e);
        mu = H.lift_points(rad * e);
        mu32 = single(mu);

        % ---- FP64 fixed-reference checks --------------------------------
        Bm = H.B_mu_matrix(mu);
        orth  = max(abs(Bm' * J * Bm - J), [], 'all');
        bmu0  = max(abs(H.B_mu_apply(mu, mu) - [1; zeros(d, 1)]));
        hyper = 0;
        distp = 0;
        invrt = 0;
        pair  = 0;
        margmin64 = inf;
        dirs = cell(numel(rs), ndir);
        for kr = 1:numel(rs)
            r = rs(kr);
            rho_sum = 0;
            for k = 1:ndir
                uhat = rand_orth(e);
                dirs{kr, k} = uhat;
                u = [0; uhat];
                y = cosh(r) * mu + sinh(r) * u;
                hyper = max(hyper, abs(q_of(y) - 1));
                By = H.B_mu_apply(mu, y);
                hyper = max(hyper, abs(q_of(By) - 1));
                Bmu = H.B_mu_apply(mu, mu);
                distp = max(distp, abs(H.lorentz_distance(mu, y) - ...
                    H.lorentz_distance(Bmu, By)));
                invrt = max(invrt, max(abs(H.B_mu_inv_apply(mu, By) - y)));
                invrt = max(invrt, max(abs(H.B_mu_inv_apply(mu, Bmu) - mu)));
                S = [1; zeros(d, 1)] + H.reflection_apply(By);
                [~, ~, marg, rho] = H.lorentz_normalize_checked(S);
                pairerr = abs(rho - r/2);
                pair = max(pair, pairerr);
                rho_sum = rho_sum + rho;
                pair_err(di, ri, kr) = max(nanmax1(pair_err(di, ri, kr)), pairerr);
                mv = [margin_of(mu), margin_of(y), margin_of(By), marg];
                margmin64 = min([margmin64, mv]);
                [marg_all, marg_where] = upd_min(marg_all, marg_where, ...
                    min(mv), sprintf('d=%d radius=%.1f r=%.2f fp64', d, rad, r));
            end
            pair_rho(di, ri, kr) = rho_sum / ndir;
        end

        % ---- FP32 fixed-reference checks --------------------------------
        Bm32 = H.B_mu_matrix(mu32);
        orth32 = double(max(abs(Bm32' * J32 * Bm32 - J32), [], 'all'));
        bmu032 = double(max(abs(H.B_mu_apply(mu32, mu32) - single([1; zeros(d, 1)]))));
        hyper32 = 0; distp32 = 0; invrt32 = 0; pair32 = 0;
        margmin32 = inf;
        for kr = 1:numel(rs)
            r = rs(kr);
            for k = 1:ndir
                uhat = dirs{kr, k};
                u = [0; uhat];
                y32 = single(cosh(r)) * mu32 + single(sinh(r)) * single(u);
                hyper32 = max(hyper32, double(abs(q_of(y32) - 1)));
                By32 = H.B_mu_apply(mu32, y32);
                hyper32 = max(hyper32, double(abs(q_of(By32) - 1)));
                Bmu32 = H.B_mu_apply(mu32, mu32);
                d1 = H.lorentz_distance(mu32, y32);
                d2 = H.lorentz_distance(Bmu32, By32);
                distp32 = max(distp32, double(abs(d1 - d2)));
                invrt32 = max(invrt32, double(max(abs(H.B_mu_inv_apply(mu32, By32) - y32))));
                S32 = single([1; zeros(d, 1)]) + H.reflection_apply(By32);
                [~, ~, marg32, rho32] = H.lorentz_normalize_checked(S32);
                pair32 = max(pair32, abs(double(rho32) - r/2));
                mv32 = [margin_of(mu32), margin_of(y32), margin_of(By32), double(marg32)];
                margmin32 = min([margmin32, mv32]);
                [marg_all32, ~] = upd_min(marg_all32, '', min(mv32), '');
            end
        end

        per_d(di, :) = [orth, bmu0, hyper, distp, invrt, pair];
        per_d32(di, :) = [orth32, bmu032, hyper32, distp32, invrt32, pair32];
        per_rad64(ri) = max(per_rad64(ri), pair);
        per_rad32(ri) = max(per_rad32(ri), pair32);

        vals = {orth, bmu0, hyper, distp, invrt, pair, margmin64};
        names = {'orth_J', 'B_mu_mu_minus_O', 'hyperboloid_residual', ...
                 'distance_preservation', 'inverse_roundtrip', 'pair_property', ...
                 'min_margin_q_over_t2'};
        vals32 = {orth32, bmu032, hyper32, distp32, invrt32, pair32, margmin32};
        for c = 1:6
            check_rows(end+1, :) = {d, rad, names{c}, vals{c}};
            check_rows(end+1, :) = {d, rad, [names{c} '_fp32'], vals32{c}};
        end
        check_rows(end+1, :) = {d, rad, names{7}, vals{7}};
        check_rows(end+1, :) = {d, rad, [names{7} '_fp32'], marg_all32};
    end
end

% pair table rows: one row per (d,radius,r)
for di = 1:numel(ds)
    for ri = 1:numel(radii)
        for kr = 1:numel(rs)
            pair_rows(end+1, :) = {ds(di), radii(ri), rs(kr), ...
                pair_rho(di, ri, kr), pair_err(di, ri, kr)};
        end
    end
end

H.write_csv(fullfile(OUT, 'lr1_checks.csv'), ...
    {'d', 'radius', 'check', 'value'}, check_rows);
H.write_csv(fullfile(OUT, 'lr1_pair.csv'), ...
    {'d', 'radius', 'r', 'rho_local', 'err_vs_half'}, pair_rows);

% ---- figure ---------------------------------------------------------------
di8 = find(ds == 8, 1);
fig = figure('Visible', 'off', 'Color', 'w');
subplot(1, 2, 1); hold on; box on; grid on;
for ri = 1:numel(radii)
    plot(rs, squeeze(pair_rho(di8, ri, :)), '-o', 'LineWidth', 1.1, ...
        'MarkerSize', 4);
end
plot(rs, rs/2, 'k--', 'LineWidth', 1.3);
xlabel('geodesic distance r');
ylabel('rho_{local}');
title('LR pair property (d=8)');
legend([arrayfun(@(x) sprintf('|z_{\\mu}|=%.1f', x), radii, ...
    'UniformOutput', false), {'r/2'}], 'Location', 'northwest');
subplot(1, 2, 2); hold on; box on; grid on;
for ri = 1:numel(radii)
    semilogy(rs, max(squeeze(pair_err(di8, ri, :)), realmin), '-o', ...
        'LineWidth', 1.1, 'MarkerSize', 4);
end
semilogy(rs, 1e-12 * ones(size(rs)), 'k--', 'LineWidth', 1.0);
xlabel('geodesic distance r');
ylabel('|rho_{local} - r/2|');
title('LR pair error (FP64)');
print(fig, fullfile(FIG, 'lr1_pair.png'), '-dpng', '-r150');
close(fig);

% ---- summary --------------------------------------------------------------
fid = fopen(fullfile(OUT, 'lr1_summary.txt'), 'w', 'n', 'UTF-8');
fprintf(fid, 'LR1 local-reference checks (FP64 unless _fp32 is stated)\n');
fprintf(fid, 'grid: d in {%s}; background radius |z_mu| in {%s};\n', ...
    num2str(ds), num2str(radii));
fprintf(fid, '      geodesic r in {%s}; %d random tangent directions per cell.\n\n', ...
    num2str(rs), ndir);
fprintf(fid, 'Aggregate maxima over the full grid (FP64):\n');
fprintf(fid, '  max |B_mu^T J B_mu - J|          = %.3e\n', max(per_d(:,1)));
fprintf(fid, '  max |B_mu(mu) - O|               = %.3e\n', max(per_d(:,2)));
fprintf(fid, '  max |q-1| on generated points     = %.3e\n', max(per_d(:,3)));
fprintf(fid, '  max |d(Bx,By) - d(x,y)|           = %.3e\n', max(per_d(:,4)));
fprintf(fid, '  max |B_mu^{-1}(B_mu(V)) - V|      = %.3e\n', max(per_d(:,5)));
fprintf(fid, '  max |rho_local - r/2| (all radii) = %.3e\n', max(per_d(:,6)));
fprintf(fid, 'Aggregate maxima over the full grid (FP32):\n');
fprintf(fid, '  max |B_mu^T J B_mu - J|          = %.3e\n', max(per_d32(:,1)));
fprintf(fid, '  max |B_mu(mu) - O|               = %.3e\n', max(per_d32(:,2)));
fprintf(fid, '  max |q-1| on generated points     = %.3e\n', max(per_d32(:,3)));
fprintf(fid, '  max |d(Bx,By) - d(x,y)|           = %.3e\n', max(per_d32(:,4)));
fprintf(fid, '  max |B_mu^{-1}(B_mu(V)) - V|      = %.3e\n', max(per_d32(:,5)));
fprintf(fid, '  max |rho_local - r/2| (all radii) = %.3e\n\n', max(per_d32(:,6)));
fprintf(fid, 'Pair property by radius (max over d, r and directions):\n');
fprintf(fid, '  radius   max_err_FP64   max_err_FP32   FP64<=1e-12\n');
for ri = 1:numel(radii)
    fprintf(fid, '  %6.1f   %.3e     %.3e     %s\n', radii(ri), ...
        per_rad64(ri), per_rad32(ri), pass_str(per_rad64(ri) <= 1e-12));
end
fprintf(fid, '\nMin cone margin q/t^2 over all points: %.6f (%s)\n', ...
    marg_all, marg_where);
fprintf(fid, 'Min FP32 cone margin q/t^2:            %.6f\n', marg_all32);
fprintf(fid, 'Requirement: FP64 pair error <= 1e-12 for radius <= 2: %s\n', ...
    pass_str(all(per_rad64(radii <= 2) <= 1e-12)));
fprintf(fid, 'High radii (4,6) are reported separately; they are informational.\n\n');
fprintf(fid, 'Per-d maxima (FP64):\n');
fprintf(fid, '  d    orth_J      B_mu(mu)-O   |q-1|       dist_pres    inverse      pair\n');
for di = 1:numel(ds)
    fprintf(fid, '  %2d   %.3e   %.3e   %.3e   %.3e   %.3e   %.3e\n', ...
        ds(di), per_d(di,1), per_d(di,2), per_d(di,3), per_d(di,4), ...
        per_d(di,5), per_d(di,6));
end
fclose(fid);

fprintf('LR1 done: max orth %.3e, max pair %.3e (radii<=2 pass=%s), min margin %.4f\n', ...
    max(per_d(:,1)), max(per_d(:,6)), ...
    pass_str(all(per_rad64(radii <= 2) <= 1e-12)), marg_all);

% ---------------------------------------------------------------------------
function q = q_of(P)
q = P(1,:,:).^2 - sum(P(2:end,:,:).^2, 1);
end

function m = margin_of(P)
q = q_of(P);
t = P(1,:,:);
m = min(q(:) ./ t(:).^2);
end

function u = rand_orth(e)
d = numel(e);
u = randn(d, 1);
u = u - (u' * e) * e;
n = norm(u);
while n < 1e-10
    u = randn(d, 1);
    u = u - (u' * e) * e;
    n = norm(u);
end
u = u / n;
end

function s = pass_str(ok)
if ok
    s = 'PASS';
else
    s = 'FAIL';
end
end

function v = nanmax1(x)
if isnan(x)
    v = -inf;
else
    v = x;
end
end

function [best, where] = upd_min(best, where, cand, tag)
if cand < best
    best = cand;
    where = tag;
end
end
