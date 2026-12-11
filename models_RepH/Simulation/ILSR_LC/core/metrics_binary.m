function M = metrics_binary(score, label, thr)
% METRICS_BINARY  Tie-aware AUPRC/AUROC and threshold metrics.
%   score,label : vectors; label in {0,1}; thr default 0.5.
if nargin < 3, thr = 0.5; end
score = score(:); label = logical(label(:));
[sall, ord] = sort(score,'descend');
y = label(ord);
M.auprc = local_ap(sall, y);
M.auroc = local_auc(sall, y);
pred = score > thr;
P = sum(label); N = sum(~label);
tp = sum(pred & label); fp = sum(pred & ~label); fn = P - tp; tn = N - fp;
M.f1 = 2*tp / max(2*tp + fp + fn, 1);
M.iou = tp / max(tp + fp + fn, 1);
M.recall = tp / max(P,1);
M.precision = tp / max(tp+fp,1);
M.oa = (tp+tn) / max(P+N,1);
M.thr = thr; M.n = numel(label); M.pos_rate = P / max(numel(label),1);
end

function ap = local_ap(sall, y)
n = numel(y); P = sum(y);
if P == 0, ap = 0; return; end
tp = cumsum(double(y)); fp = cumsum(double(~y));
ap = 0; prev = 0; i = 1;
while i <= n
    j = i; while j < n && sall(j+1) == sall(i), j = j + 1; end
    prec = tp(j) / max(tp(j)+fp(j), 1);
    rec = tp(j) / P;
    ap = ap + (rec - prev) * prec;
    prev = rec; i = j + 1;
end
end

function auc = local_auc(sall, y)
n = numel(y); P = sum(y); N = n - P;
if P == 0 || N == 0, auc = 0.5; return; end
ranks = (n:-1:1)';
i = 1;
while i <= n
    j = i; while j < n && sall(j+1) == sall(i), j = j + 1; end
    ranks(i:j) = mean(ranks(i:j)); i = j + 1;
end
auc = (sum(ranks(y)) - P*(P+1)/2) / (P*N);
end
