function [w, dw] = softmax_w(alpha)
% SOFTMAX_W  Nonnegative fusion weights summing to one, plus the Jacobian.
a = alpha(:) - max(alpha(:));
e = exp(a);
w = e / sum(e);
if nargout > 1
    dw = (diag(w) - w * w.');
end
end
