%% s13v2_run.m -- 运行 S13-v2 学习型 Q/K 检索网格（Python）+ 汇总分析
here = fileparts(mfilename('fullpath'));
cmd = sprintf('cd /d "%s" && python run_grid.py', here);
[st, out] = system(cmd); disp(out);
if st ~= 0, error('run_grid.py failed (exit %d)', st); end
cmd = sprintf('cd /d "%s" && python analyze_s13v2.py', here);
[st, out] = system(cmd); disp(out);
if st ~= 0, error('analyze_s13v2.py failed (exit %d)', st); end
