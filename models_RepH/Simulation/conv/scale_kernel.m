function Ws = scale_kernel(W, s)
% 逐输出通道缩放核: Ws(:,:,:,co) = s(co)*W(:,:,:,co)
% s: (1,Cout)
Ws = W .* reshape(s, 1, 1, 1, []);
end
