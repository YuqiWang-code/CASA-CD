clear;
d=8; rng(7); S=32;
ub = randn(d,1); ub=ub/norm(ub);
e1=[1;zeros(d-1,1)]; e1=e1-(e1'*ub)*ub; e1=e1/norm(e1);
e2=randn(d,1); e2=e2-(e2'*ub)*ub; e2=e2-(e2'*e1)*e1; e2=e2/norm(e2);
e45=(e1+e2)/sqrt(2);
pm=false(S); pm(randperm(S*S, round(0.1*S*S)))=true;
X=zeros(d+1,S,S); zbg=4*ub; r=0.25;
for i=1:S; for j=1:S
  z=zbg; if pm(i,j); z=exp_dir(z,r,e45); end
  X(:,i,j)=[sqrt(1+z'*z); z];
end; end
ofs=[1 0]; bad=0;
for i=1:S-ofs(1); for j=1:S-ofs(2)
  if pm(i,j)==pm(i+ofs(1),j+ofs(2)); continue; end
  Y=X(:,i+ofs(1),j+ofs(2)); Z=X(:,i,j);
  U=bmu_apply(Z,Y); S2=[1;zeros(d,1)]+reflect(U);
  q=S2(1)^2-sum(S2(2:end).^2); t=S2(1);
  if q<=0 || ~isfinite(q) || t<=0
    bad=bad+1;
    if bad<=3; fprintf('bad pair (%d,%d): q=%.3e t=%.3e minS=%.3e\n',i,j,q,t,min(abs(S2))); end
  end
end; end
fprintf('bad pairs %d\n', bad);

function z2 = exp_dir(z, r, e)
t = sqrt(1+z'*z);
u = [(z'*e)/t; e];
nrm = sqrt(max(1-(z'*e)^2/(1+z'*z), 1e-15));
w = u/nrm;
Y = cosh(r)*[t;z] + sinh(r)*w;
z2 = Y(2:end);
end
function W = bmu_apply(mu, V)
t = mu(1); z = mu(2:end); s = V(1); w = V(2:end);
zw = z'*w;
W = [t*s-zw; -s*z + w + (zw/(1+t))*z];
end
function Rv = reflect(V)
Rv = V; Rv(2:end) = -Rv(2:end);
end
