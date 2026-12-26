function export_srs_reference(outputPath)
%EXPORT_SRS_REFERENCE Export independent NR sounding fixtures with 5G Toolbox.
% From the repository root, choose a new path for a fresh export:
% matlab -singleCompThread -batch "addpath('scripts'); export_srs_reference('/tmp/nr_srs.json')"
% https://www.mathworks.com/help/5g/ref/nrsrs.html
% https://www.mathworks.com/help/5g/ref/nrsrsindices.html
% https://www.mathworks.com/help/5g/ref/nrsrsconfig.html
% No SionnaSim code, existing reference vectors or measured data are inputs.
assert(nargin == 1 && ~isfile(outputPath), 'Supply a new output file.');
toolbox = ver('5g');
assert(~isempty(toolbox), 'Requires MATLAB 5G Toolbox.');
out.source = 'MATLAB 5G Toolbox';
out.matlab_release = version('-release');
out.toolbox_version = toolbox.Version;
out.spacing_hz = 30000;
out.slot = 0;
out.symbol_start = 12;
out.symbol_count = 2;
out.ports = 2;
out.layout = 'k, symbol (zero-based), base I/Q, port 0 I/Q, port 1 I/Q';

% name, carrier RBs, start RB, comb, offset, cyclic shift, ID, C_SRS, B_SRS, b_hop
% Last three cases sound a 4 RB subband of 8 RB. Only b_hop changes for
% cases 3 and 4, from the no-hop boundary to consecutive symbol hopping.
cases = {
    'comb2_default', 4, 0, 2, 0, 0, 0, 0, 0, 0;
    'comb4_upper',  12, 8, 4, 3, 1, 7, 0, 0, 0;
    'comb2_fixed',   8, 0, 2, 1, 2, 7, 1, 1, 1;
    'comb2_hop',     8, 0, 2, 1, 2, 7, 1, 1, 0;
    'comb4_hop',     8, 0, 4, 3, 1, 7, 1, 1, 0;
};
for j = 1:size(cases, 1)
    [name, nrb, start, comb, offset, cs, id, c, b, h] = cases{j,:};
    carrier = nrCarrierConfig('NSizeGrid',nrb,'NStartGrid',0, ...
        'SubcarrierSpacing',out.spacing_hz/1000,'NSlot',out.slot,'NFrame',0);
    srs = nrSRSConfig('NumSRSPorts',out.ports,'SymbolStart',out.symbol_start, ...
        'NumSRSSymbols',out.symbol_count,'Repetition',1, ...
        'ResourceType','aperiodic','SRSPeriod','on','FrequencyStart',start, ...
        'NRRC',0,'CSRS',c,'BSRS',b,'BHop',h,'KTC',comb,'KBarTC',offset, ...
        'CyclicShift',cs,'GroupSeqHopping','neither','NSRSID',id);
    ind = nrSRSIndices(carrier,srs);
    [pilot,info] = nrSRS(carrier,srs);
    assert(isequal(size(ind),size(pilot)) && size(pilot,2) == out.ports);
    [k,l,p] = ind2sub([12*nrb 14 out.ports], double(ind));
    assert(isequal(k(:,1),k(:,2)) && isequal(l(:,1),l(:,2)));
    assert(all(p(:,1)==1) && all(p(:,2)==2) && numel(unique(l))==out.symbol_count);
    assert(all(k(:) >= 1 & k(:) <= 12*nrb));
    % A second independent toolbox call isolates the cyclic phase. It does
    % not assume that the Python and MATLAB base sequences are identical.
    srs.NumSRSPorts = 1;
    srs.CyclicShift = 0;
    base = nrSRS(carrier,srs);
    assert(isequal(nrSRSIndices(carrier,srs),ind(:,1)));
    vector = struct('name',name,'grid_prb',nrb,'start_prb',start, ...
        'comb',comb,'offset',offset,'cyclic_shift',cs,'sequence_id',id, ...
        'csrs',c,'bsrs',b,'bhop',h,'alpha_rad',info.Alpha);
    vector.rows = [k(:,1)-1 l(:,1)-1 real(base) imag(base) ...
        real(pilot(:,1)) imag(pilot(:,1)) real(pilot(:,2)) imag(pilot(:,2))];
    assert(all(isfinite(vector.rows(:))));
    fprintf('%s: %d rows, first k per symbol =',name,size(ind,1));
    fprintf(' %d',k(1:size(ind,1)/out.symbol_count:end,1)-1);
    fprintf('\n');
    out.cases(j) = vector;
end
text = [jsonencode(out) newline];
fid = fopen(outputPath,'w','n','UTF-8');
assert(fid >= 0, 'Cannot create output.');
cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
assert(fprintf(fid,'%s',text)==numel(text));
end
