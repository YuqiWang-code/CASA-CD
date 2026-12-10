function write_csv(fname, header, rows)
% WRITE_CSV  Minimal CSV writer (no toolboxes).
%   header : cellstr
%   rows   : cell array of strings, one row per line
fid = fopen(fname, 'w');
if fid < 0
    error('write_csv:open', 'Cannot open %s for writing.', fname);
end
fprintf(fid, '%s\n', strjoin(header, ','));
for i = 1:size(rows, 1)
    fprintf(fid, '%s\n', strjoin(rows(i, :), ','));
end
fclose(fid);
end
