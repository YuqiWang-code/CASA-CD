function G = ilsr_backward(X, P, Ls, parts, w, GM)
% ILSR_BACKWARD  Analytic gradients of an ILSR configuration.
%   dL/dM = GM = g_S * X'  (batch summed), with S = sum_i w_i L_i X.
%   dL/dw_i     = <GM, L_i>                 -> softmax backprop to alpha
%   dL/dtheta_i = <w_i * GM, dL_i/dtheta_i> -> Cayley / boost backprop
% X is unused except to document the shape convention; it is kept so callers
% do not have to special-case batches.
%#ok<*INUSD>
K = numel(Ls);
w = w(:);
a = zeros(K, 1);
for i = 1:K
    a(i) = sum(GM(:) .* Ls{i}(:));
end
G.alpha = w .* (a - sum(w .* a));
G.b   = cell(1, K);
G.raw = cell(1, K);
for i = 1:K
    GL = w(i) * GM;
    switch P.kind{i}
        case 'I'
            G.b{i}   = [];
            G.raw{i} = [];
        case 'BR'
            B  = parts{i}.B;
            R  = parts{i}.R;
            GB = GL * R';
            GR = B' * GL;
            GU = GR(2:end, 2:end);
            G.raw{i} = cayley_backward(parts{i}.C, GU);
            G.b{i}   = boost_backward(GB, P.b{i}, parts{i}.dB);
        case 'RB'
            B  = parts{i}.B;
            R  = parts{i}.R;
            GR = GL * B';
            GB = R' * GL;
            GU = GR(2:end, 2:end);
            G.raw{i} = cayley_backward(parts{i}.C, GU);
            G.b{i}   = boost_backward(GB, P.b{i}, parts{i}.dB);
    end
end
end
