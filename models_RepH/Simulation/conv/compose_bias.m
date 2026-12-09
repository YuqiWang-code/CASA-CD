function bc = compose_bias(b1, b2, W2)
% DBB Eq(13): 1x1(b1) + k×k(b2,W2) 组合后的偏置
% b1: (Cmid,1), b2: (Cout,1), W2: (k,k,Cmid,Cout)
[~,~,Cmid,Cout] = size(W2);
bc = b2(:);
for co = 1:Cout
    s = 0;
    for cm = 1:Cmid
        s = s + b1(cm)*sum(W2(:,:,cm,co),'all');
    end
    bc(co) = bc(co) + s;
end
end
