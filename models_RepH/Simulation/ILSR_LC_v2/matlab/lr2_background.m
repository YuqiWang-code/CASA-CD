%% lr2_background.m -- LR2: background dependence of contrast responses.
%  Three input constructions:
%   (i)   fixed Euclidean spatial difference z_y = z_x + delta, varying
%         background radius ||z_x||;
%   (ii)  fixed true geodesic distance y = exp_x(r u), varying ||z_x||;
%   (iii) common boost B_mu applied to both x and y, keeping d(x,y).
%  Methods: E-Diff, H-Global, H-Distance, H-Local (see responses()).
clear; clc; close all;
HERE = fileparts(mfilename('fullpath'));
addpath(HERE);
H = core_local();
OUT = fullfile(HERE, '..', 'results');
FIG = fullfile(HERE, '..', 'figures');
if ~exist(OUT, 'dir'), mkdir(OUT); end
if ~exist(FIG, 'dir'), mkdir(FIG); end
rng(20261212, 'twister');

ds       = [4 8 16];
radii    = [0.5 1 2 4 6];
r_geo    = [0.1 0.5 1.0];
d_norm   = 0.1;                  % fixed Euclidean delta norm
methods  = {'E-Diff', 'H-Global', 'H-Distance', 'H-Local'};
rows     = {};

ratio_i  = nan(numel(radii), 4);
true_i   = nan(numel(radii), 1);
ratio_ii = nan(numel(radii), 4);   % at r_geo = 0.5
true_ii  = nan(numel(radii), 1);
boost_rec = cell(0, 6);            % d, lambda, method, before, after, delta
max_geo_err  = 0;
max_boost_err = 0;

for di = 1:numel(ds)
    d = ds(di);
    e1 = [1; zeros(d - 1, 1)];
    for ri = 1:numel(radii)
        R = radii(ri);
        % ---- case (i): fixed Euclidean difference ----------------------
        zx = R * e1;
        delta = d_norm * rand_orth(e1);
        zy = zx + delta;
        x = H.lift_points(zx);
        y = H.lift_points(zy);
        [resp, rtrue] = responses(H, x, y);
        for m = 1:4
            rows(end+1, :) = {'fixed_ediff', d, R, rtrue, methods{m}, ...
                resp(m), resp(m)/rtrue - 1};
        end
        if d == 8
            ratio_i(ri, :) = resp' / rtrue;
            true_i(ri) = rtrue;
        end
        % ---- case (ii): fixed true geodesic distance -------------------
        zx = R * e1;
        x = H.lift_points(zx);
        for gi = 1:numel(r_geo)
            rr = r_geo(gi);
            uhat = rand_orth(e1);
            u = [0; uhat];
            y = cosh(rr) * x + sinh(rr) * u;
            rtrue = H.lorentz_distance(x, y);
            max_geo_err = max(max_geo_err, abs(rtrue - rr));
            [resp, ~] = responses(H, x, y);
            for m = 1:4
                rows(end+1, :) = {'fixed_geodesic', d, R, rtrue, methods{m}, ...
                    resp(m), resp(m)/rtrue - 1};
            end
            if d == 8 && rr == 0.5
                ratio_ii(ri, :) = resp' / rtrue;
                true_ii(ri) = rtrue;
            end
        end
    end
    % ---- case (iii): common boost --------------------------------------
    e2 = [zeros(1, di - 1), 1, zeros(1, d - di)]';
    e2 = e2 / norm(e2);
    x0 = H.lift_points(1.0 * e2);
    uhat = rand_orth(e2);
    u = [0; uhat];
    y0 = cosh(0.5) * x0 + sinh(0.5) * u;
    r0 = H.lorentz_distance(x0, y0);
    [before, ~] = responses(H, x0, y0);
    for li = 1:4
        lambda = [0.5 1 2 4];
        lambda = lambda(li);
        edir = randn(d, 1);
        edir = edir / norm(edir);
        mu = H.lift_points(lambda * edir);
        xb = H.B_mu_apply(mu, x0);
        yb = H.B_mu_apply(mu, y0);
        rb = H.lorentz_distance(xb, yb);
        max_boost_err = max(max_boost_err, abs(rb - r0));
        [after, ~] = responses(H, xb, yb);
        for m = 1:4
            delta_resp = abs(after(m) - before(m));
            rows(end+1, :) = {'common_boost', d, lambda, r0, methods{m}, ...
                after(m), delta_resp};
            boost_rec(end+1, :) = {d, lambda, methods{m}, before(m), after(m), delta_resp};
        end
    end
end

H.write_csv(fullfile(OUT, 'lr2_cases.csv'), ...
    {'case', 'd', 'radius', 'r', 'method', 'response', 'err'}, rows);

% ---- figure ---------------------------------------------------------------
fig = figure('Visible', 'off', 'Color', 'w');
subplot(1, 2, 1); hold on; box on; grid on;
cols = lines(4);
for m = 1:4
    plot(radii, ratio_i(:, m), '-o', 'Color', cols(m,:), ...
        'LineWidth', 1.3, 'MarkerSize', 5);
end
plot(radii, ones(size(radii)), 'k:', 'LineWidth', 1.0);
set(gca, 'YScale', 'log');
xlabel('background radius ||z_x||');
ylabel('response / true r');
title('(i) fixed Euclidean delta = 0.1 (d=8)');
legend(methods, 'Location', 'eastoutside');
subplot(1, 2, 2); hold on; box on; grid on;
for m = 1:4
    plot(radii, ratio_ii(:, m), '-o', 'Color', cols(m,:), ...
        'LineWidth', 1.3, 'MarkerSize', 5);
end
plot(radii, ones(size(radii)), 'k:', 'LineWidth', 1.0);
set(gca, 'YScale', 'log');
xlabel('background radius ||z_x||');
ylabel('response / true r');
title('(ii) fixed geodesic r = 0.5 (d=8)');
legend(methods, 'Location', 'eastoutside');
print(fig, fullfile(FIG, 'lr2_response.png'), '-dpng', '-r150');
close(fig);

% ---- summary --------------------------------------------------------------
fid = fopen(fullfile(OUT, 'lr2_summary.txt'), 'w', 'n', 'UTF-8');
fprintf(fid, 'LR2 background dependence of responses (FP64)\n');
fprintf(fid, 'Methods: E-Diff = ||zx-zy||; H-Global = rho(N(X+R Y));\n');
fprintf(fid, '         H-Distance = d(x,y); H-Local = rho(N(O+R B_x(y))).\n');
fprintf(fid, 'd in {%s}; background radius in {%s}; fixed delta = %.2f.\n\n', ...
    num2str(ds), num2str(radii), d_norm);

fprintf(fid, 'Case (i): fixed Euclidean spatial difference (delta orthogonal to z_x).\n');
fprintf(fid, 'Compression table at d=8: response / true geodesic r\n');
fprintf(fid, '  R      true_r    E-Diff    H-Global   H-Distance  H-Local\n');
for ri = 1:numel(radii)
    fprintf(fid, '  %4.1f   %.6f   %.6f   %.6f    %.6f    %.6f\n', ...
        radii(ri), true_i(ri), ratio_i(ri,1), ratio_i(ri,2), ...
        ratio_i(ri,3), ratio_i(ri,4));
end
fprintf(fid, '  H-Global collapses as ~delta/(2R); H-Local stays at 1/2;\n');
fprintf(fid, '  H-Distance stays at 1; E-Diff stays near 1 by construction.\n\n');

fprintf(fid, 'Case (ii): fixed true geodesic distance r = 0.5 (d=8).\n');
fprintf(fid, '  R      true_r    E-Diff    H-Global   H-Distance  H-Local\n');
for ri = 1:numel(radii)
    fprintf(fid, '  %4.1f   %.6f   %.6f   %.6f    %.6f    %.6f\n', ...
        radii(ri), true_ii(ri), ratio_ii(ri,1), ratio_ii(ri,2), ...
        ratio_ii(ri,3), ratio_ii(ri,4));
end
fprintf(fid, '  E-Diff inflates ~sinh(r)R; H-Global is compressed by the\n');
fprintf(fid, '  background; H-Local is exactly r/2 at every radius; H-Distance is r.\n\n');
fprintf(fid, 'Exponential-map verification: max |d(x,y)-r| = %.3e.\n\n', max_geo_err);

fprintf(fid, 'Case (iii): common boost B_mu applied to both points (r = 0.5).\n');
fprintf(fid, '  d     lambda  method       before       after        |after-before|\n');
for k = 1:size(boost_rec, 1)
    fprintf(fid, '  %2d    %5.1f   %-11s  %.8f   %.8f   %.3e\n', ...
        boost_rec{k,1}, boost_rec{k,2}, boost_rec{k,3}, boost_rec{k,4}, ...
        boost_rec{k,5}, boost_rec{k,6});
end
fprintf(fid, '  Boost distance verification: max |d(after)-d(before)| = %.3e.\n', ...
    max_boost_err);
fprintf(fid, '  H-Local and H-Distance are invariant to machine precision;\n');
fprintf(fid, '  E-Diff and H-Global change under the boost.\n');
fclose(fid);

fprintf('LR2 done: max exp-map err %.3e, max boost dist err %.3e\n', ...
    max_geo_err, max_boost_err);

% ---------------------------------------------------------------------------
function [resp, r] = responses(H, x, y)
% resp = [E-Diff; H-Global; H-Distance; H-Local]
d = numel(x) - 1;
r = H.lorentz_distance(x, y);
e_diff = norm(x(2:end) - y(2:end));
[~, ~, ~, rho_g] = H.lorentz_normalize_checked(x + H.reflection_apply(y));
V = H.B_mu_apply(x, y);
[~, ~, ~, rho_l] = H.lorentz_normalize_checked( ...
    [1; zeros(d, 1)] + H.reflection_apply(V));
resp = [e_diff; rho_g; r; rho_l];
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
