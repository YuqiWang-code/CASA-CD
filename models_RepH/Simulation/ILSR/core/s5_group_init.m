function G = s5_group_init(name, d, D, Mstar, st, INIT)
% S5_GROUP_INIT  Parameter containers for every S5 arm.
%   INIT (optional) supplies the shared initialization of s5_init.
if nargin < 6; INIT = []; end
% S5_GROUP_INIT  Parameter containers for every S5 arm.
m = d + 1;
G = struct('name', name, 'd', d, 'm', m, 'kind', '', 'params', {{}}, ...
           'nparams', 0, 'D', {D}, 'G', 0, 'rot', {{}}, 'bo', {{}}, 'dup', {{}}, 'Ed', {{}}, 'euclid', false);
switch name
    case 'H-Direct-dict'
        G.kind = 'dict_direct';
        G.params = {zeros(numel(D), 1)};
        G.nparams = numel(D);
    case {'H-Rep-dict', 'H-Rep-dict-Folded'}
        G.kind = 'dict_rep';
        G.G = 4;
        G.params = {zeros(G.G, 1), zeros(numel(D), 1)};
        G.nparams = G.G + numel(D);
    case {'H-Rep', 'H-Rep-Folded'}
        G.kind = 'ilsr';
        if isempty(INIT)
            G.params = {0.6*randn(st, d*(d-1)/2, 1), 0.6*randn(st, d, 1), zeros(4, 1)};
        else
            G.params = {INIT.raw, INIT.b, INIT.w};
        end
        G.nparams = d*(d-1)/2 + d + 4;
    case 'H-Plain-cone'
        G.kind = 'cone';
        G.params = {eye(m)};
        G.nparams = m*m;
    case 'H-Rep-Init'
        G.kind = 'cone';
        if isempty(INIT)
            raw = 0.6*randn(st, d*(d-1)/2, 1); b = 0.6*randn(st, d, 1);
            Lb = s5_ilsr_branch_list(raw, b, d);
            G.params = {0.25*Lb{1} + 0.25*Lb{2} + 0.25*Lb{3} + 0.25*Lb{4}};
        else
            G.params = {INIT.M0};
        end
        G.nparams = m*m;
    case 'H-Single-Isometry'
        G.kind = 'single';
        G.params = {0.6*randn(st, d*(d-1)/2, 1), 0.6*randn(st, d, 1)};
        G.nparams = d*(d-1)/2 + d;
    case 'E-Plain'
        G.kind = 'e_plain';
        G.euclid = true;
        G.params = {eye(d)};
        G.nparams = d*d;
    case 'E-Rep'
        G.kind = 'e_rep';
        G.euclid = true;
        Ed = cell(1, numel(D));
        for j = 1:numel(D)
            Ed{j} = D{j}(2:end, 2:end);
        end
        G.Ed = Ed;
        G.params = {zeros(numel(D), 1)};
        G.nparams = numel(D);
    case 'H-Rep-R'
        G.kind = 'dict_rot';
        for j = 1:8
            G.rot{end+1} = lorentz_rotation(rotation_givens(1.0*randn(st, d*(d-1)/2, 1)));
        end
        G.params = {zeros(8, 1)};
        G.nparams = 8;
    case 'H-Rep-B'
        G.kind = 'dict_boost';
        for j = 1:8
            G.bo{end+1} = lorentz_boost(0.9*randn(st, d, 1));
        end
        G.params = {zeros(8, 1)};
        G.nparams = 8;
    case 'H-Rep-Dup'
        G.kind = 'dict_dup';
        G.dup = {lorentz_boost(0.7*randn(st, d, 1)), lorentz_boost(0.7*randn(st, d, 1)), ...
                 lorentz_boost(0.7*randn(st, d, 1)), lorentz_boost(0.7*randn(st, d, 1))};
        G.params = {zeros(4, 1)};
        G.nparams = 4;
    otherwise
        error('s5:unknownGroup', 'Unknown group %s', name);
end
end
