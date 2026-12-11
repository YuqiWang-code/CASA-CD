function G = build_arm(name, d, opts)
% BUILD_ARM  Instantiate one of the S11 arms.
%   Hyperbolic arms: H-Plain, H-Plain-C, H-Rep, H-Rep-C-Shared,
%                    H-Rep-C-Distinct, H-Rep-C-Frozen, H-Rep-C-Init, H-Dup
%   Euclidean arms:  E-Plain, E-Plain-C, E-Rep, E-Rep-C
if nargin < 3 || isempty(opts); opts = struct(); end
eta = getopt(opts, 'eta', 0.5);
scale = getopt(opts, 'scale', 0.02);
seed = getopt(opts, 'seed', 1);
wmode = getopt(opts, 'wmode', 'equal');
m = d + 1;
G = struct('name', name, 'd', d, 'm', m, 'mode', 'train', 'freeze_stats', false, ...
    'epsw', 1e-3, 'learn_w', true, 'cone', false, 'eta', [], 'support', {{}}, ...
    'rbar', {{}}, 'cbar', [], 'guide', []);
switch name
    case 'H-Plain'
        G.kind = 'plain'; G.M = 0.9 * eye(m); G.cone = false; G.cert_check = true;
    case 'H-Plain-C'
        G.kind = 'plain_c'; G.M = 0.9 * eye(m); G.cone = false; G.cert_check = true; G.eta = eta;
    case 'H-Rep'
        G = make_ilsr(G, {'BR', 'BR', 'I'}, {'full', 'full', 'full'}, [0; 0; 0], wmode);
    case 'H-Rep-C-Shared'
        G = make_ilsr(G, {'BR', 'BR', 'I'}, {'full', 'full', 'full'}, [eta; eta; 0], wmode);
    case 'H-Rep-C-Distinct'
        G = make_ilsr(G, {'I', 'BR', 'BR', 'BR'}, {'none', 'full', 'high', 'low'}, ...
            [0; eta; eta; eta], wmode);
    case 'H-Rep-C-Frozen'
        G = make_ilsr(G, {'I', 'BR', 'BR', 'BR'}, {'none', 'full', 'high', 'low'}, ...
            [0; eta; eta; eta], wmode);
        G.freeze_init = true;
    case 'H-Rep-C-Init'
        G = make_ilsr(G, {'I', 'BR', 'BR', 'BR'}, {'none', 'full', 'high', 'low'}, ...
            [0; eta; eta; eta], 'init0');
        G.copy_first = true;
    case 'H-Dup'
        G = make_ilsr(G, {'I', 'BR', 'BR', 'BR'}, {'none', 'full', 'full', 'full'}, ...
            [0; eta; eta; eta], wmode);
        G.copy_first = true; G.learn_w = false;
    case 'E-Plain'
        G.kind = 'euclid'; G.Ws = {eye(d)}; G.bs = {zeros(d, 1)}; G.alpha = 0;
    case 'E-Plain-C'
        G.kind = 'euclid'; G.Ws = {eye(d)}; G.bs = {zeros(d, 1)}; G.alpha = 0;
    case 'E-Rep'
        G.kind = 'euclid'; G.Ws = {eye(d), eye(d)}; G.bs = {zeros(d, 1), zeros(d, 1)};
        G.alpha = [0; 0];
    case 'E-Rep-C'
        G.kind = 'euclid'; G.Ws = {eye(d), eye(d), eye(d)};
        G.bs = {zeros(d, 1), zeros(d, 1), zeros(d, 1)}; G.alpha = [0; 0; 0];
    otherwise
        error('build:arm', 'Unknown arm "%s".', name);
end
G.d = d; G.m = m;
if isfield(G, 'copy_first') && G.copy_first
    G = copy_branch1(G);
end
rng(seed);
end

function G = make_ilsr(G, kinds, supports, etas, wmode)
K = numel(kinds);
d = G.d; m = G.m;
P = struct('kind', {kinds}, 'b', {cell(1, K)}, 'raw', {cell(1, K)}, 'm', m);
for i = 1:K
    if strcmp(kinds{i}, 'I')
        P.b{i} = []; P.raw{i} = [];
    else
        P.b{i} = zeros(d, 1);
        P.raw{i} = 0.02 * randn(d * (d - 1) / 2, 1);
    end
end
G.kind = 'ilsr';
G.P = P;
[G.Ls, G.parts] = ilsr_build(P);
G.eta = etas(:);
G.support = supports(:).';
G.rbar = cell(1, K);
switch wmode
    case 'equal'
        G.alpha = zeros(K, 1);
    case 'random'
        G.alpha = log(rand(K, 1) + 1e-3);
    case 'init0'
        G.alpha = [-30 * ones(K - 1, 1); 0];
        G.alpha = [0; -30 * ones(K - 1, 1)];
    otherwise
        error('build:wmode', 'Unknown weight mode "%s".', wmode);
end
end

function G = copy_branch1(G)
K = numel(G.P.kind);
for i = 2:K
    G.P.kind{i} = G.P.kind{1};
    G.P.b{i} = G.P.b{1};
    G.P.raw{i} = G.P.raw{1};
end
[G.Ls, G.parts] = ilsr_build(G.P);
end

function v = getopt(s, name, def)
if isfield(s, name); v = s.(name); else; v = def; end
end
