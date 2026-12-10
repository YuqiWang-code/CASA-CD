function w = softmax_logits(alpha)
% SOFTMAX_LOGITS  Positive weights summing to one.
alpha = alpha(:);
alpha = alpha - max(alpha);           % shift invariance for numerics
e = exp(alpha);
w = e / sum(e);
end
