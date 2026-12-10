% S4b: numerical check of Theorem 4 (non-expansion of positive-weight fusion).
% For M = sum_i w_i L_i (w_i >= 0, sum w = 1) and any X,Y on the hyperboloid:
%   d_L(N_L(M X), N_L(M Y)) <= d_L(X, Y).
% Also records direction dependence (anisotropy) of the contraction, the property
% that distinguishes "selective suppression" from one global temperature.

clear; clc;
rng(7331);
dlist   = [2 8 16];
NBranch = [2 3 5];
Nmat  = 200;    % random positive-weight matrices per (d, nbranch)
Npair = 50;     % random point pairs per matrix
rows = {};
ratios = [];
for d = dlist
    for nb = NBranch
        for mi = 1:Nmat
            L = cell(1, nb);
            for b = 1:nb
                if rand < 0.5
                    raw = 0.6 * randn(1, d*(d-1)/2);
                    L{b} = lorentz_rotation(rotation_cayley(raw));
                else
                    L{b} = lorentz_boost(0.1 + 0.7*randn(1, d));
                end
            end
            w = rand(1, nb); w = w / sum(w);
            M = zeros(d+1);
            for b = 1:nb; M = M + w(b) * L{b}; end
            [X, ~] = sample_lorentz(d, Npair, 6.0, RandStream('mt19937ar', 'Seed', 100*mi + d + nb));
            [Y, ~] = sample_lorentz(d, Npair, 6.0, RandStream('mt19937ar', 'Seed', 5000 + 100*mi + d + nb));
            dxy = lorentz_dist(X, Y);
            dmy = lorentz_dist(lorentz_normalize(M*X), lorentz_normalize(M*Y));
            keep = dxy > 1e-8;
            r = dmy(keep) ./ dxy(keep);
            ratios = [ratios; r(:)]; %#ok<AGROW>
            if mi <= 60
                rows(end+1, :) = {num_str(d), num_str(nb), num_str(mi), num_str(max(r(:))), ...
                    num_str(min(r(:))), num_str(mean(r(:))), num_str(sum(r(:) > 1 + 1e-9))}; %#ok<AGROW>
            end
        end
    end
end
write_csv(fullfile('results', 'theorem4_nonExpansion.csv'), ...
    {'d', 'nbranch', 'matrix_id', 'max_ratio', 'min_ratio', 'mean_ratio', 'violations'}, rows);

q = quantile(ratios, [0.01 0.25 0.50 0.75 0.99]);
fid = fopen(fullfile('results', 's4b_summary.txt'), 'w');
fprintf(fid, 'S4b non-expansion check (Theorem 4): ratio = d_L(N(MX),N(MY)) / d_L(X,Y)\n');
fprintf(fid, 'M = sum_i w_i L_i, w_i>=0, sum w=1; branches: Cayley rotation or boost\n');
fprintf(fid, '%d matrices x %d random pairs, radius U[0,6], d in {2,8,16}, nbranch in {2,3,5}\n', ...
    numel(dlist)*numel(NBranch)*Nmat, Npair);
fprintf(fid, 'overall: max ratio = %.6e, violations (>1+1e-9) = %d / %d\n', ...
    max(ratios), sum(ratios > 1 + 1e-9), numel(ratios));
fprintf(fid, 'ratio quantiles: q01=%.4f q25=%.4f q50=%.4f q75=%.4f q99=%.4f\n', q);
fprintf(fid, 'mean=%.4f  min=%.4e  max=%.4f\n', mean(ratios), min(ratios), max(ratios));
fprintf(fid, '\ninterpretation: ratio<1 over a broad range = selective suppression;\n');
fprintf(fid, 'one global temperature would give an identical ratio for every pair.\n');
fclose(fid);

% anisotropy of one fixed composite: equal radius, angular gap pi/3, two orientations
d = 2;
M = 0.5*lorentz_rotation(rotation_cayley(0.5)) + 0.3*lorentz_boost([0.6 0.1]) + ...
    0.2*lorentz_rotation(rotation_givens(0.3, [1 2]));
rho = [0.5 1 2 4];
aniso = zeros(numel(rho), 2);
for i = 1:numel(rho)
    for ax = 1:2
        e = zeros(2, 1); e(ax) = 1; eo = zeros(2, 1); eo(3-ax) = 1;
        X1 = lorentz_lift(rho(i) * e);
        X2 = lorentz_lift(rho(i) * (cos(pi/3)*e + sin(pi/3)*eo));
        aniso(i, ax) = lorentz_dist(lorentz_normalize(M*X1), lorentz_normalize(M*X2)) / lorentz_dist(X1, X2);
    end
end
fid = fopen(fullfile('results', 's4b_summary.txt'), 'a');
fprintf(fid, '\nfixed composite M (w=0.5/0.3/0.2): ratio for pairs along e1 vs e2, gap=pi/3\n');
for i = 1:numel(rho)
    fprintf(fid, '  rho=%.2f : ratio(e1)=%.4f  ratio(e2)=%.4f  aniso=%.4f\n', ...
        rho(i), aniso(i,1), aniso(i,2), aniso(i,1)/aniso(i,2));
end
fclose(fid);
fprintf('S4b done: %d pair ratios, max %.6e, violations %d\n', ...
    numel(ratios), max(ratios), sum(ratios > 1 + 1e-9));
