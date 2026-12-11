function [Y, S, cache] = group_forward(G, X, opts)
% GROUP_FORWARD  Forward for every arm kind.
%   kind 'ilsr'    : multi-branch centring network (see ilsrbn_forward)
%   kind 'plain'   : Y = N(M X) with a cone-legal M
%   kind 'plain_c' : Y = N(Cbar N(M X)), centring applied to the legal output
%   kind 'euclid'  : Euclidean chart arm, Y = W z + b - mean
if nargin < 3 || isempty(opts); opts = struct(); end
mode = G.mode;
if isfield(opts, 'mode'); mode = opts.mode; end
X = double(X);
switch G.kind
    case 'ilsr'
        [Y, S, cache] = ilsrbn_forward(G, X, opts);
    case 'plain'
        S = G.M * X;
        [Y, repair] = normalize_repair(S);
        cache = struct('X', X, 'S', S, 'M', G.M, 'mode', mode, 'repair', repair);
    case 'plain_c'
        S0 = G.M * X;
        [Y0, repair0] = normalize_repair(S0);
        if strcmp(mode, 'train') && ~G.freeze_stats
            a = ones(size(X, 2), 1) / size(X, 2);
            [nu, r0] = weighted_mean_lorentz(Y0, a);
        else
            nu = G.cbar;
            r0 = [];
            a = [];
        end
        [C, mueta] = center_boost(nu, G.eta(1));
        S = C * S0;
        [Y, repair] = normalize_repair(S);
        cache = struct('X', X, 'S', S, 'S0', S0, 'Y0', Y0, 'M', G.M, 'nu', nu, ...
            'r0', r0, 'C', C, 'mueta', mueta, 'a', a, 'mode', mode, ...
            'repair', repair0 + repair);
    case 'euclid'
        [Y, cache] = euclid_forward(G, X, opts);
        S = Y;
    otherwise
        error('group:kind', 'Unknown arm kind "%s".', G.kind);
end
end
