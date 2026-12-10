function [auc, tpr, fpr] = auc_score(score, label)
% AUC_SCORE  ROC AUC via rank statistics, plus the ROC curve.
%   score : higher means more likely positive
%   label : logical / 0-1 vector
score = score(:);
label = logical(label(:));
pos = sum(label);
neg = numel(label) - pos;
if pos == 0 || neg == 0
    auc = NaN; tpr = []; fpr = []; return;
end
[~, order] = sort(score, 'descend');
l = label(order);
tp = cumsum(l);
fp = cumsum(~l);
tpr = [0; tp / pos];
fpr = [0; fp / neg];

% Mann-Whitney statistic with average ranks for ties (equal to trapezoid AUC)
r = rank_data(score);
auc = (sum(r(label)) - pos * (pos + 1) / 2) / (pos * neg);
end
