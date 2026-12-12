% la_verify.m -- run the Python LA1-LA4 acceptance script and print its output.
here = fileparts(mfilename('fullpath'));
[st, out] = system(sprintf('cd /d "%s" && python la_verify.py', here));
fprintf('%s', out);
if st ~= 0
    error('la_verify.py failed with exit code %d', st);
end
