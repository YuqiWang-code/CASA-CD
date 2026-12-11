function write_csv(path, header, rows)
% WRITE_CSV  Write a cell-of-cells CSV with UTF-8 encoding (header cellstr).
fid = fopen(path,'w','n','UTF-8');
if fid < 0, error('LC:IO','Cannot open %s', path); end
fprintf(fid,'%s\n', strjoin(header, ','));
for i = 1:size(rows,1)
    cells = cellfun(@num_str, rows(i,:), 'UniformOutput', false);
    fprintf(fid,'%s\n', strjoin(cells, ','));
end
fclose(fid);
end
