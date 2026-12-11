%% lr3_fold.m -- LR3: expanded/folded path equivalence and negative controls.
%  Paths in each frame:
%    A_raw  = expanded raw sum S (global frame) or S_local (local frame)
%    A_norm = N(A_raw)
%    B      = folded raw S before normalization
%    C      = folded normalized Y
%  Checks: A_raw == B, A_norm == C, plus cross checks and FP32 versions.
%  Negative controls: mismatched per-branch reference mu, skipped mass
%  renormalization, zero padding instead of replicate, illegal kernel.
clear; clc; close all;
HERE = fileparts(mfilename('fullpath'));
addpath(HERE);
H = core_local();
OUT = fullfile(HERE, '..', 'results');
if ~exist(OUT, 'dir'), mkdir(OUT); end
rng(20261213, 'twister');

ktypes = {'rand_softplus', 'rand_uniform', 'degenerate_b0', ...
          'branch_h_only', 'branch_v_only', 'boundary_identity_zero', ...
          'dominant_b', 'no_identity'};
ds    = [2 8 16];
sizes = [8 32];
radii = [0.3 1 3];

path_rows = {};
neg_rows  = {};
frames = {'global', 'local'};
for fi = 1:2
    fn = frames{fi};
    st.(fn) = struct('rawAB', 0, 'normAB', 0, 'rawAC', 0, 'normAC', 0, ...
        'bn', 0, 'd2', 0, 'f32raw', 0, 'f32norm', 0, 'f32rel', 0, ...
        'guard', inf, 'mCmin', inf, 'mCmax', 0);
end
guard_id_max = 0;
mC_all_min = inf; mC_where = '';
ncase = 0;

for ti = 1:numel(ktypes)
    ktype = ktypes{ti};
    for di = 1:numel(ds)
        d = ds(di);
        for si = 1:numel(sizes)
            sz = sizes(si);
            for ri = 1:numel(radii)
                rad = radii(ri);
                ncase = ncase + 1;
                X = make_data(d, sz, rad);
                [c, h, v, ik] = make_kernel(ktype);
                [a, b] = H.lc_fold(c, h, v, ik);

                % ---------------- global frame -------------------------
                og = struct('frame', 'global');
                [YA, SA] = H.lc_operator_expanded(X, c, h, v, ik, og);
                [YB, SB, infoB] = H.lc_operator_folded(X, a, b, og);
                rawAB = max(abs(SA(:) - SB(:)));
                normAB = max(abs(YA(:) - SB(:)));
                rawAC = max(abs(SA(:) - YB(:)));
                normAC = max(abs(YA(:) - YB(:)));
                [~, SAn] = H.lc_operator_expanded(X, c, h, v, ik, ...
                    struct('frame', 'global', 'branchNorm', true));
                bn = max(abs(SAn(:) - SB(:)));
                YA2 = H.lc_operator_expanded(YA, c, h, v, ik, og);
                YB2 = H.lc_operator_folded(YA, a, b, og);
                d2 = max(abs(YA2(:) - YB2(:)));
                guardG = max(abs(YA(:) - X(:)));
                [~, ~, mCg] = H.lorentz_normalize_checked(SA);
                mCgmin = min(mCg(:)); mCgmax = max(mCg(:));

                X32 = single(X);
                c32 = single(c); h32 = single(h);
                v32 = single(v); ik32 = single(ik);
                [a32, b32] = H.lc_fold(c32, h32, v32, ik32);
                [YA32, SA32] = H.lc_operator_expanded(X32, c32, h32, v32, ik32, og);
                [YB32, SB32] = H.lc_operator_folded(X32, a32, b32, og);
                f32raw = max(abs(double(SA32(:)) - double(SB32(:))));
                f32norm = max(abs(double(YA32(:)) - double(YB32(:))));
                f32rel = f32raw / max(abs(SB(:)));

                add = @(met, val) {ktype, d, sz, rad, 'global', met, val};
                path_rows(end+1, :) = add('raw_exp_minus_raw_fold', rawAB);
                path_rows(end+1, :) = add('norm_exp_minus_raw_fold', normAB);
                path_rows(end+1, :) = add('raw_exp_minus_norm_fold', rawAC);
                path_rows(end+1, :) = add('norm_exp_minus_norm_fold', normAC);
                path_rows(end+1, :) = add('branchNorm_fused_minus_raw_fold', bn);
                path_rows(end+1, :) = add('depth2_norm_exp_minus_norm_fold', d2);
                path_rows(end+1, :) = add('fp32_raw_exp_minus_raw_fold', f32raw);
                path_rows(end+1, :) = add('fp32_norm_exp_minus_norm_fold', f32norm);
                path_rows(end+1, :) = add('fp32_raw_rel_err', f32rel);
                path_rows(end+1, :) = add('guard_norm_vs_input', guardG);
                path_rows(end+1, :) = add('min_margin_raw', mCgmin);

                st.global.rawAB = max(st.global.rawAB, rawAB);
                st.global.normAB = max(st.global.normAB, normAB);
                st.global.rawAC = max(st.global.rawAC, rawAC);
                st.global.normAC = max(st.global.normAC, normAC);
                st.global.bn = max(st.global.bn, bn);
                st.global.d2 = max(st.global.d2, d2);
                st.global.f32raw = max(st.global.f32raw, f32raw);
                st.global.f32norm = max(st.global.f32norm, f32norm);
                st.global.f32rel = max(st.global.f32rel, f32rel);
                st.global.mCmin = min(st.global.mCmin, mCgmin);
                st.global.mCmax = max(st.global.mCmax, mCgmax);

                % ---------------- local frame --------------------------
                ol = struct('frame', 'local');
                [YAl, SAl, iAl] = H.lc_operator_expanded(X, c, h, v, ik, ol);
                [YBl, SBl, iBl] = H.lc_operator_folded(X, a, b, ol);
                lrawAB = max(abs(SAl(:) - SBl(:)));
                lnormAB = max(abs(iAl.Y_local(:) - iBl.Y_local(:)));
                gnormAB = max(abs(YAl(:) - YBl(:)));
                lrawAC = max(abs(SAl(:) - iBl.Y_local(:)));
                [~, SAnl] = H.lc_operator_expanded(X, c, h, v, ik, ...
                    struct('frame', 'local', 'branchNorm', true));
                bnl = max(abs(SAnl(:) - SBl(:)));
                YAl2 = H.lc_operator_expanded(YAl, c, h, v, ik, ol);
                YBl2 = H.lc_operator_folded(YAl, a, b, ol);
                d2l = max(abs(YAl2(:) - YBl2(:)));
                guardL = max(abs(YAl(:) - X(:)));
                [~, ~, mCl] = H.lorentz_normalize_checked(SAl);
                mClmin = min(mCl(:)); mClmax = max(mCl(:));

                [YAl32, SAl32, iAl32] = H.lc_operator_expanded( ...
                    X32, c32, h32, v32, ik32, ol);
                [YBl32, SBl32, iBl32] = H.lc_operator_folded( ...
                    X32, a32, b32, ol);
                f32rawl = max(abs(double(SAl32(:)) - double(SBl32(:))));
                f32norml = max(abs(double(iAl32.Y_local(:)) - ...
                    double(iBl32.Y_local(:))));
                f32rell = f32rawl / max(abs(SBl(:)));

                addl = @(met, val) {ktype, d, sz, rad, 'local', met, val};
                path_rows(end+1, :) = addl('local_raw_exp_minus_raw_fold', lrawAB);
                path_rows(end+1, :) = addl('local_norm_exp_minus_norm_fold', lnormAB);
                path_rows(end+1, :) = addl('global_norm_exp_minus_norm_fold', gnormAB);
                path_rows(end+1, :) = addl('local_raw_exp_minus_norm_fold', lrawAC);
                path_rows(end+1, :) = addl('branchNorm_fused_minus_raw_fold', bnl);
                path_rows(end+1, :) = addl('depth2_global_norm_exp_minus_norm_fold', d2l);
                path_rows(end+1, :) = addl('fp32_local_raw_exp_minus_raw_fold', f32rawl);
                path_rows(end+1, :) = addl('fp32_local_norm_exp_minus_norm_fold', f32norml);
                path_rows(end+1, :) = addl('fp32_local_raw_rel_err', f32rell);
                path_rows(end+1, :) = addl('guard_norm_vs_input', guardL);
                path_rows(end+1, :) = addl('min_margin_raw', mClmin);

                st.local.rawAB = max(st.local.rawAB, lrawAB);
                st.local.normAB = max(st.local.normAB, lnormAB);
                st.local.rawAC = max(st.local.rawAC, lrawAC);
                st.local.normAC = max(st.local.normAC, gnormAB);
                st.local.bn = max(st.local.bn, bnl);
                st.local.d2 = max(st.local.d2, d2l);
                st.local.f32raw = max(st.local.f32raw, f32rawl);
                st.local.f32norm = max(st.local.f32norm, f32norml);
                st.local.f32rel = max(st.local.f32rel, f32rell);
                st.local.mCmin = min(st.local.mCmin, mClmin);
                st.local.mCmax = max(st.local.mCmax, mClmax);

                if strcmp(ktype, 'boundary_identity_zero')
                    guard_id_max = max(guard_id_max, min(guardG, guardL));
                else
                    gmin = min(guardG, guardL);
                    if gmin < st.global.guard
                        st.global.guard = gmin;
                    end
                end
                if mCgmin < mC_all_min
                    mC_all_min = mCgmin;
                    mC_where = sprintf('%s d=%d size=%d rad=%.1f', ...
                        ktype, d, sz, rad);
                end
                if mClmin < mC_all_min
                    mC_all_min = mClmin;
                    mC_where = sprintf('%s d=%d size=%d rad=%.1f (local)', ...
                        ktype, d, sz, rad);
                end
            end
        end
    end
end

H.write_csv(fullfile(OUT, 'lr3_paths.csv'), ...
    {'case', 'd', 'size', 'radius', 'frame', 'metric', 'value'}, path_rows);

% ======================= negative controls ================================
d = 8; sz = 16; rad = 1.0;
X = make_data(d, sz, rad);
[c, h, v, ik] = make_kernel('rand_softplus');
[a, b] = H.lc_fold(c, h, v, ik);
og = struct('frame', 'global');
ol = struct('frame', 'local');
[YA, SA, iA] = H.lc_operator_expanded(X, c, h, v, ik, og);
[YB, SB] = H.lc_operator_folded(X, a, b, og);
[YAl, SAl, iAl] = H.lc_operator_expanded(X, c, h, v, ik, ol);
[YBl, SBl] = H.lc_operator_folded(X, a, b, ol);
d1 = d + 1;
mu = reshape(X, d1, []);
Slist = iAl.Slist;
muR = reshape(replicate(X, 0, 1), d1, []);
muD = reshape(replicate(X, 1, 0), d1, []);
muL = reshape(replicate(X, 0, -1), d1, []);
muU = reshape(replicate(X, -1, 0), d1, []);

% (a) different reference mu per branch
Smis = H.B_mu_apply(muR, reshape(Slist{1}, d1, [])) + ...
       H.B_mu_apply(muD, reshape(Slist{2}, d1, [])) + ...
       H.B_mu_apply(muL, reshape(Slist{3}, d1, [])) + ...
       H.B_mu_apply(muU, reshape(Slist{4}, d1, []));
[Ylmis, ~] = H.lorentz_normalize_checked(Smis);
Ygmis = H.B_mu_inv_apply(mu, Ylmis);
Ygmis_r = reshape(Ygmis, size(X));
mis = max(abs(Ygmis_r(:) - YAl(:)));
neg_rows(end+1, :) = {'mismatched_reference_mu', d, sz, rad, 'local', ...
    'max_abs_diff_vs_shared_mu', mis, ...
    'neighbor mu per branch; fold assumes one shared mu; must be large'};

% (b) skip mass renormalization: fuse unit branches with equal weights
Sbad = zeros(size(X), 'like', X);
for j = 1:4
    Sb = iA.Slist{j};
    if all(Sb(:) == 0)
        continue;
    end
    [Yb, ~] = H.lorentz_normalize_checked(Sb);
    Sbad = Sbad + Yb;
end
[Ybad, ~] = H.lorentz_normalize_checked(Sbad);
eqm = max(abs(Ybad(:) - YB(:)));
neg_rows(end+1, :) = {'equal_mass_branch_fusion', d, sz, rad, 'global', ...
    'max_abs_diff_vs_raw_fold', eqm, ...
    'branch fusion with unit masses instead of sqrt(q); must be nonzero'};

% (c) zero padding instead of replicate padding
YAz = H.lc_operator_expanded(X, c, h, v, ik, ...
    struct('frame', 'global', 'padding', 'zero'));
YBz = H.lc_operator_folded(X, a, b, ...
    struct('frame', 'global', 'padding', 'zero'));
zc = max(abs(YAz(:) - YBz(:)));
zv = max(abs(YAz(:) - YA(:)));
neg_rows(end+1, :) = {'zero_padding_path_consistency', d, sz, rad, 'global', ...
    'norm_exp_minus_norm_fold', zc, ...
    'expanded vs folded under zero padding; consistent paths'};
neg_rows(end+1, :) = {'zero_padding_vs_replicate', d, sz, rad, 'global', ...
    'max_abs_diff', zv, ...
    'zero padding changes border outputs; must be nonzero'};

% (d) illegal kernel: mixed-sign folded kernel violating kt >= |ks|
a_il = zeros(3); b_il = zeros(3); b_il(2, 2) = -1;
caught = 0; caughtId = ''; caughtMsg = '';
try
    H.lc_operator_folded(X, a_il, b_il, og);
catch err
    caught = 1;
    caughtId = err.identifier;
    caughtMsg = err.message;
end
neg_rows(end+1, :) = {'illegal_kernel_kt_lt_ks', d, sz, rad, 'global', ...
    'error_caught', caught, caughtId};
neg_rows(end+1, :) = {'illegal_kernel_kt_lt_ks', d, sz, rad, 'global', ...
    'error_message_len', numel(caughtMsg), caughtMsg};

% extra: negative branch coefficient rejected by lc_fold
negC = 0; negId = '';
try
    H.lc_fold(-ones(3), zeros(1, 2), zeros(1, 2), 0);
catch err2
    negC = 1;
    negId = err2.identifier;
end
neg_rows(end+1, :) = {'negative_branch_coeff_rejected', d, sz, rad, '-', ...
    'error_caught', negC, negId};

H.write_csv(fullfile(OUT, 'lr3_negctrl.csv'), ...
    {'control', 'd', 'size', 'radius', 'frame', 'metric', 'value', 'note'}, ...
    neg_rows);

% ============================== summary ===================================
fid = fopen(fullfile(OUT, 'lr3_summary.txt'), 'w', 'n', 'UTF-8');
fprintf(fid, 'LR3 expanded/folded path equivalence and negative controls (FP64 unless stated)\n');
fprintf(fid, 'Cases: %d = %d kernel types x d{%s} x size{%s} x radius{%s}; replicate padding.\n', ...
    ncase, numel(ktypes), num2str(ds), num2str(sizes), num2str(radii));
fprintf(fid, 'Path labels: A_raw = expanded raw S; A_norm = N(A_raw); B = folded raw S;\n');
fprintf(fid, 'C = folded normalized Y.  A_norm == C is the operator equality; A_raw == B\n');
fprintf(fid, 'is the equivalence of the algebraic expansions.\n\n');

fprintf(fid, 'Global frame, FP64 maxima over all cases:\n');
fprintf(fid, '  |A_raw - B|                          = %.3e\n', st.global.rawAB);
fprintf(fid, '  |A_norm - C|                         = %.3e\n', st.global.normAC);
fprintf(fid, '  |A_norm - B| (expected ~ |1-sqrt(q)|)  = %.3e\n', st.global.normAB);
fprintf(fid, '  |A_raw - C| (expected ~ |sqrt(q)-1|)   = %.3e\n', st.global.rawAC);
fprintf(fid, '  |branchNorm fusion - B|              = %.3e\n', st.global.bn);
fprintf(fid, '  depth 2: |exp - fold|                = %.3e\n', st.global.d2);
fprintf(fid, '  FP32 |A_raw - B|                     = %.3e\n', st.global.f32raw);
fprintf(fid, '  FP32 |A_norm - C|                    = %.3e\n', st.global.f32norm);
fprintf(fid, '  FP32 raw relative error              = %.3e\n', st.global.f32rel);
fprintf(fid, '  min / max raw cone margin q/t^2      = %.6f / %.6f\n', ...
    st.global.mCmin, st.global.mCmax);
fprintf(fid, '\nLocal frame (B_mu with mu = center input), FP64 maxima:\n');
fprintf(fid, '  |A_raw - B| local                    = %.3e\n', st.local.rawAB);
fprintf(fid, '  |A_norm - C| local coords            = %.3e\n', st.local.normAB);
fprintf(fid, '  |A_norm - C| global coords           = %.3e\n', st.local.normAC);
fprintf(fid, '  |A_raw - C| local coords             = %.3e\n', st.local.rawAC);
fprintf(fid, '  |branchNorm fusion - B|              = %.3e\n', st.local.bn);
fprintf(fid, '  depth 2: |exp - fold|                = %.3e\n', st.local.d2);
fprintf(fid, '  FP32 |A_raw - B| local               = %.3e\n', st.local.f32raw);
fprintf(fid, '  FP32 |A_norm - C| local coords       = %.3e\n', st.local.f32norm);
fprintf(fid, '  FP32 raw relative error              = %.3e\n', st.local.f32rel);
fprintf(fid, '  min / max raw cone margin q/t^2      = %.6f / %.6f\n', ...
    st.local.mCmin, st.local.mCmax);
fprintf(fid, '\nNo-op guard: min over non-identity cases, max|Y - X| = %.3e.\n', ...
    st.global.guard);
fprintf(fid, 'Identity-kernel control: max|Y - X| = %.3e (exact identity by construction).\n', ...
    guard_id_max);
fprintf(fid, 'Overall min raw cone margin: %.6f (%s).\n', mC_all_min, mC_where);

fprintf(fid, '\nNegative controls (d=8, 16x16, radius=1, rand_softplus):\n');
for k = 1:size(neg_rows, 1)
    if isnumeric(neg_rows{k, 7})
        val = neg_rows{k, 7};
    else
        val = NaN;
    end
    fprintf(fid, '  %-34s %-28s %.3e  %s\n', neg_rows{k,1}, neg_rows{k,6}, ...
        val, neg_rows{k,8});
end
fprintf(fid, '\nNotes: with non-negative branch coefficients (c,h,v,i >= 0) the folded\n');
fprintf(fid, 'condition kt = a+b >= |a-b| = |ks| holds identically, so an illegal\n');
fprintf(fid, 'kernel cannot be produced by lc_fold; the negative control feeds a\n');
fprintf(fid, 'mixed-sign folded kernel directly to the operator, which must raise\n');
fprintf(fid, 'LCv2:IllegalKernel.  The illegal-kernel check is therefore a rejection\n');
fprintf(fid, 'test of the legality guard, not of a reachable LC parameterization.\n');
fclose(fid);

fprintf('LR3 done: global raw %.3e norm %.3e fp32 %.3e | local raw %.3e norm %.3e | d2 %.3e\n', ...
    st.global.rawAB, st.global.normAC, st.global.f32raw, st.local.rawAB, ...
    st.local.normAB, st.global.d2);

% ============================ local helpers ===============================
function X = make_data(d, sz, rad)
zt = randn(d, sz, sz);
n = sqrt(sum(zt.^2, 1));
zt = rad * zt ./ n;
X = zeros(d + 1, sz, sz);
X(1, :, :) = sqrt(1 + sum(zt.^2, 1));
X(2:end, :, :) = zt;
end

function [c, h, v, ik] = make_kernel(ktype)
switch ktype
    case 'rand_softplus'
        c = 0.12 * softplus(randn(3));
        h = 0.12 * softplus(randn(1, 2));
        v = 0.12 * softplus(randn(1, 2));
        ik = 0.12 * softplus(randn());
    case 'rand_uniform'
        c = 0.30 * rand(3);
        h = 0.30 * rand(1, 2);
        v = 0.30 * rand(1, 2);
        ik = 0.30 * rand();
    case 'degenerate_b0'
        c = 0.30 * rand(3) + 0.05;
        h = zeros(1, 2);
        v = zeros(1, 2);
        ik = 0;
    case 'branch_h_only'
        c = zeros(3);
        h = 0.25 * rand(1, 2) + 0.05;
        v = zeros(1, 2);
        ik = 0;
    case 'branch_v_only'
        c = zeros(3);
        h = zeros(1, 2);
        v = 0.25 * rand(1, 2) + 0.05;
        ik = 0;
    case 'boundary_identity_zero'
        c = zeros(3);
        c(2, 2) = 1;
        h = zeros(1, 2);
        v = zeros(1, 2);
        ik = 0;
    case 'dominant_b'
        c = 0.03 * rand(3);
        h = 0.60 * rand(1, 2) + 0.10;
        v = 0.60 * rand(1, 2) + 0.10;
        ik = 0;
    case 'no_identity'
        c = 0.25 * rand(3);
        h = zeros(1, 2);
        v = zeros(1, 2);
        ik = 0;
    otherwise
        error('lr3:badType', 'Unknown kernel type %s', ktype);
end
end

function Y = replicate(X, dy, dx)
Y = X(:, max(1, min(size(X, 2), (1:size(X, 2)) + dy)), ...
    max(1, min(size(X, 3), (1:size(X, 3)) + dx)));
end

function s = softplus(x)
s = max(x, 0) + log1p(exp(-abs(x)));
end
