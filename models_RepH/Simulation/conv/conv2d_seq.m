function Y = conv2d_seq(X, W1, b1, W2, b2, padb1)
% DBB III 两阶段: 1x1 卷积(W1,b1) 后接 k×k 卷积(W2,b2)
% padb1 = true : 1x1 输出在越界处以 b1 常数填充 => 与组合卷积处处严格相等
% padb1 = false: 越界处按 0 填充（torch 语义）=> 内部像素相等, 边界有偏置伪影
[Hx,Wx,Cin,N] = size(X);
[~,~,Cin2,Cmid] = size(W1);
[k,~,Cmid2,Cout] = size(W2);
assert(Cin==Cin2 && Cmid==Cmid2, 'conv2d_seq: 通道不匹配');
pad = floor(k/2);
Y = zeros(Hx,Wx,Cout,N);
for nb = 1:N
    for co = 1:Cout
        for i = 1:Hx
            for j = 1:Wx
                acc = b2(co);
                for cm = 1:Cmid
                    for u = 1:k
                        for v = 1:k
                            ii = i + (u-1) - pad; jj = j + (v-1) - pad;
                            if ii>=1 && ii<=Hx && jj>=1 && jj<=Wx
                                zq = b1(cm);
                                for ci = 1:Cin
                                    zq = zq + W1(1,1,ci,cm)*X(ii,jj,ci,nb);
                                end
                            elseif padb1
                                zq = b1(cm);
                            else
                                zq = 0;
                            end
                            acc = acc + W2(u,v,cm,co)*zq;
                        end
                    end
                end
                Y(i,j,co,nb) = acc;
            end
        end
    end
end
end
