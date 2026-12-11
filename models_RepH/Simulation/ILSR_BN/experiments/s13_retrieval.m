% S13  Change-prototype retrieval through a Lorentz-attention readout.
% Synthetic HRA-like stream.  Per scene: shared context h, position content c,
% a true change direction u, independent nuisance a, noise eps.
%   F_A = h + c + a_A + eps,  F_B = h + c + u*amp + a_B + eps
%   T = (F_A+F_B)/2, D = F_B-F_A
% amp is 0.90 on half of the changed positions and 0.25 on the other half, so
% weak and strong changes are mixed in the same scene.  A fixed shared
% projection maps T/D to d dimensions, then a fixed lift maps to the Lorentz
% hyperboloid.  Prototypes are Euclidean cell means of D lifted afterwards
% (identical for every arm).  Readout:
%   A_ij = softmax_j(-d_L^2(Q'_i,K'_j)/(2 tau^2)),  s_i = sum_j A_ij p_Kj
% This script compares *fixed* geometry operators; the trained arms of the
% protocol (H-w-eta / E-w) are not executed here and the report says so.
clear; clc;
here = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(here, '..', 'core')));
addpath(genpath(fullfile(here, '..', '..', 'ILSR', 'core')));
outdir = fullfile(here, '..', 'results');
d = 4; Npos = 64; Kprot = 16; tau = 1.0;
nTr = 40; nTe = 20; noise = 0.35; cfrac = 0.20;
seeds = [7, 8];
names = {'H-id', 'H-iso', 'E-iso', 'H-id-oracle'};
rows = {};
for si = 1:numel(seeds)
    sd = seeds(si);
    Dtr = gen_scenes(d, Npos, Kprot, nTr, noise, cfrac, sd);
    Dte = gen_scenes(d, Npos, Kprot, nTe, noise, cfrac, sd + 200);
    for ai = 1:numel(names)
        nm = names{ai};
        switch nm
            case 'H-id'
                Mh = eye(d + 1);
            case 'H-iso'
                Mh = rand_isometry(d, sd);
            case 'E-iso'
                Mh = rand_orth(d, sd);
            case 'H-id-oracle'
                Mh = eye(d + 1);
        end
        if strcmp(nm, 'H-id-oracle')
            Do = Dte; Do.Qz = Dte.QzB;
            sS = readout(Do, Mh, tau, d);
        else
            sS = readout(Dte, Mh, tau, d);
        end
        m = metrics(sS, Dte, Mh);
        fprintf('%d %-16s auroc %.3f auprc %.3f f1 %.3f weak %.3f pseudo %.3f bg %.3f top1 %.3f\n', ...
            sd, nm, m.auroc, m.auprc, m.f1, m.weak, m.pseudo, m.bg, m.top1);
        rows(end + 1, :) = {num_str(sd), nm, num_str(m.auroc), num_str(m.auprc), ...
            num_str(m.f1), num_str(m.weak), num_str(m.pseudo), num_str(m.bg), num_str(m.top1)}; %#ok<SAGROW>
    end
end
write_csv(fullfile(outdir, 's13_retrieval.csv'), ...
    {'seed', 'arm', 'auroc', 'auprc', 'f1', 'weak_recall', 'pseudo_fpr', 'bg_fpr', 'top1_state'}, rows);
fprintf('wrote s13_retrieval.csv\n');

% ------------------------------------------------------------------ data
function D = gen_scenes(d, Npos, Kprot, nScene, noise, cfrac, sd)
rng(sd);
P = orth(randn(d, d));
cells = cell_index(Npos);
Nq = Npos * nScene; Nk = Kprot * nScene;
Qz = zeros(d, Nq); QzB = zeros(d, Nq); Kz = zeros(d, Nk); Kp = zeros(1, Nk);
Y = zeros(1, Nq); Amp = zeros(1, Nq); Ps = zeros(1, Nq);
for s = 1:nScene
    h = randn(d, 1); c = 0.5 * randn(d, Npos);
    u = randn(d, 1); u = u / norm(u);
    aA = 0.5 * randn(d, 1); aB = 0.5 * randn(d, 1);
    y = zeros(1, Npos);
    idx = randperm(Npos, round(cfrac * Npos)); y(idx) = 1;
    pseudo = zeros(1, Npos);
    ip = find(y == 0); pseudo(ip(1:round(0.5 * numel(ip)))) = 1;
    amp = zeros(1, Npos); ch = find(y == 1); hf = round(numel(ch) / 2);
    amp(ch(1:hf)) = 0.90; amp(ch(hf + 1:end)) = 0.25;
    FA = h + c + aA + noise * randn(d, Npos);
    FB = h + c + u * amp + aB + noise * randn(d, Npos);
    sl = (s - 1) * Npos + (1:Npos);
    Qz(:, sl) = P * ((FA + FB) / 2);
    QzB(:, sl) = P * FB;
    Y(sl) = y; Amp(sl) = amp; Ps(sl) = pseudo;
    Dif = FB - FA;
    for j = 1:Kprot
        sel = (cells == j); col = (s - 1) * Kprot + j;
        Kz(:, col) = P * mean(Dif(:, sel), 2);
        Kp(col) = mean(y(sel));
    end
end
D = struct('Qz', Qz, 'QzB', QzB, 'Kz', Kz, 'Kp', Kp, 'Y', Y, 'Amp', Amp, 'Pseudo', Ps);
end

function c = cell_index(Npos)
r = 4; c = zeros(1, Npos);
for t = 1:Npos
    c(t) = floor((t - 1) / (r * r)) * r + mod(floor((t - 1) / r), r) + 1;
end
end

% ------------------------------------------------------------------ ops
function Z = lift(A)
Z = [sqrt(1 + sum(A .^ 2, 1)); A];
end

function S = apply_M(M, A)
Z = lift(A);
S = M * Z;
q = S(1, :) .^ 2 - sum(S(2:end, :) .^ 2, 1);
S = S ./ sqrt(max(q, 1e-12));
end

function s = readout(D, M, tau, d)
if numel(M) == (d + 1) ^ 2
    Q = apply_M(M, D.Qz); K = apply_M(M, D.Kz);
else
    Q = lift(M * D.Qz); K = lift(M * D.Kz);
end
J = diag([1, -ones(1, size(Q, 1) - 1)]);
dd = 2 * (Q.' * J * K) - 2;
X = -dd / (2 * tau ^ 2);
X = X - max(X, [], 2);
E = exp(X); A = E ./ sum(E, 2);
s = (A * D.Kp(:)).';
end

function m = metrics(s, D, M)
y = D.Y(:); amp = D.Amp(:); ps = D.Pseudo(:);
m.auroc = auroc(s(:), y);
m.auprc = auprc(s(:), y);
pred = s(:) >= 0.5;
tp = sum(pred & y == 1); fp = sum(pred & y == 0); fn = sum(~pred & y == 1);
m.f1 = 2 * tp / max(1e-12, 2 * tp + fp + fn);
m.weak = mean(pred(amp > 0 & amp <= 0.30));
m.pseudo = mean(pred(ps == 1 & y == 0));
m.bg = mean(pred(ps == 0 & y == 0));
if numel(M) == (size(D.Qz, 1) + 1) ^ 2
    Q = apply_M(M, D.Qz); K = apply_M(M, D.Kz);
else
    Q = lift(M * D.Qz); K = lift(M * D.Kz);
end
J = diag([1, -ones(1, size(Q, 1) - 1)]);
dd = 2 * (Q.' * J * K) - 2;
[~, j] = min(dd, [], 2);
m.top1 = mean((D.Kp(j).' >= 0.5) == (y > 0.5));
end

function a = auroc(s, y)
[~, ord] = sort(s); r = zeros(size(s)); r(ord) = 1:numel(s);
n1 = sum(y == 1); n0 = numel(y) - n1;
a = (sum(r(y == 1)) - n1 * (n1 + 1) / 2) / max(1e-12, n1 * n0);
end

function a = auprc(s, y)
[~, ord] = sort(s, 'descend'); yy = y(ord).';
tp = cumsum(yy == 1); fp = cumsum(yy == 0);
prec = tp ./ max(1, tp + fp); rec = tp / max(1e-12, sum(yy == 1));
a = sum(prec .* [rec(1), diff(rec)]);
end

function M = rand_isometry(d, sd)
rng(sd + 900); A = randn(d + 1); [U, ~, V] = svd(A); M = U * V.';
end

function W = rand_orth(d, sd)
rng(sd + 700); A = randn(d); [U, ~, V] = svd(A); W = U * V.';
end
