function g = branch_param_grads(kind, P, parts, idx, GL)
% BRANCH_PARAM_GRADS  Convert dL/dL_i into gradients for the branch parameters.
g = struct('b', [], 'raw', []);
switch kind
    case 'I'
        return
    case 'BR'
        B = parts.B; R = parts.R;
        GB = GL * R';
        GR = B' * GL;
    case 'RB'
        B = parts.B; R = parts.R;
        GR = GL * B';
        GB = R' * GL;
    otherwise
        error('ilsrbn:branch', 'Unknown branch kind "%s".', kind);
end
GU = GR(2:end, 2:end);
g.raw = cayley_backward(parts.C, GU);
g.b = boost_backward(GB, P.b{idx}, parts.dB);
end
