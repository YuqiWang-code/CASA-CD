function y = repblock_forward(blk, x)
% LRepVGG 训练期前向：y = exp_o( sum_i alpha_i * (BN_i(W_i z + b_i)) ), z = log_o(x)
%   x: (n+1) x N, y: (n+1) x N
z = log_lorentz(x, blk.c);
N = size(z, 2); v = zeros(blk.n, N);
for i = 1:numel(blk.br)
    br = blk.br{i};
    switch br.type
        case 'full',     W = br.W; b = br.b;
        case 'diag',     W = diag(br.w); b = br.b;
        case 'identity', W = eye(blk.n); b = zeros(blk.n,1);
        case 'seq',      W = br.W2*br.W1; b = br.b;
        case 'pool',     W = br.P; b = br.b;
        otherwise, error('unknown branch type: %s', br.type);
    end
    u = W*z + b;
    if br.has_bn
        [Ws, bs] = fold_bn(W, b, br.bn);
        u = Ws*z + bs;
    end
    v = v + br.alpha*u;
end
y = exp_lorentz(v, blk.c);
end
