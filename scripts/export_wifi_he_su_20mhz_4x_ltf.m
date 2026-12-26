function export_wifi_he_su_20mhz_4x_ltf(outputPath)
%EXPORT_WIFI_HE_SU_20MHZ_4X_LTF Generate an independent HE-LTF test vector.
% From the repository root use MATLAB R2025a with WLAN Toolbox
% matlab -singleCompThread -batch "addpath('scripts'); export_wifi_he_su_20mhz_4x_ltf"
% Public API references
% https://www.mathworks.com/help/wlan/ref/wlanhesuconfig.html
% https://www.mathworks.com/help/wlan/ref/wlanwaveformgenerator.html
% https://www.mathworks.com/help/wlan/ref/wlanfieldindices.html
% https://www.mathworks.com/help/wlan/ref/wlanheofdminfo.html
% https://www.mathworks.com/help/wlan/ref/wlanhedemodulate.html
% https://www.mathworks.com/help/wlan/ref/wlanheltfchannelestimate.html

if nargin == 0
    root = fileparts(fileparts(mfilename('fullpath')));
    outputPath = fullfile(root, 'tests', 'fixtures', 'wifi_he_su_20mhz_4x_ltf.json');
end
toolbox = ver('wlan');
assert(~isempty(toolbox) && license('test','WLAN_System_Toolbox'), ...
    'An available WLAN Toolbox license is required.');

% No edge taper. Sample 1 of the field is the beginning of the prefix.
cfg = wlanHESUConfig('ChannelBandwidth','CBW20', ...
    'NumTransmitAntennas',1, 'NumSpaceTimeStreams',1, ...
    'GuardInterval',3.2, 'HELTFType',4, 'MCS',0, 'APEPLength',100);
data = zeros(8 * getPSDULength(cfg), 1);
waveform = wlanWaveformGenerator(data, cfg, 'WindowTransitionTime',0);
indices = wlanFieldIndices(cfg);
info = wlanHEOFDMInfo('HE-LTF', cfg);
samples = waveform(indices.HELTF(1):indices.HELTF(2), 1);
n = info.FFTLength;
cp = info.CPLength;
k = info.ActiveFrequencyIndices(:);
bins = info.ActiveFFTIndices(:);
assert(n == 256 && cp == 64 && numel(samples) == n + cp);
assert(isequal(k, [-122:-2, 2:122].') && isequal(bins, k + n/2 + 1));
assert(max(abs(samples(1:cp) - samples(n+1:end))) < 1e-12);

% Direct FFT of the actual useful samples, with no gain or phase fitting.
useful = samples(cp+1:end);
spectrum = fftshift(fft(useful));
demod = wlanHEDemodulate(samples, 'HE-LTF', cfg, 'OFDMSymbolOffset',1);
channel = wlanHELTFChannelEstimate(demod, cfg);
gain = -0.3 + 0.7i;
rx = wlanHEDemodulate(gain * samples, 'HE-LTF', cfg, 'OFDMSymbolOffset',1);
complexChannel = wlanHELTFChannelEstimate(rx, cfg);
signs = sign(real(demod(:)));
scale = n / sqrt(numel(k));
assert(all(abs(signs) == 1) && max(abs(demod(:) - signs)) < 1e-12);
assert(max(abs(spectrum(bins) - scale * signs)) < 1e-12);
assert(max(abs(spectrum(setdiff(1:n, bins)))) < 1e-12);
assert(max(abs(channel(:) - 1)) < 1e-12);
assert(max(abs(complexChannel(:) - gain)) < 1e-12);

pairs = @(v) [real(v(:)), imag(v(:))];
out = struct;
out.source = 'MATLAB WLAN Toolbox';
out.matlab_release = version('-release');
out.toolbox_version = toolbox.Version;
out.vector = 'HE SU CBW20 4x HE-LTF SISO';
out.mcs = cfg.MCS;
out.apep_length_bytes = cfg.APEPLength;
out.window_transition_time_s = 0;
out.ofdm_symbol_offset = 1;
out.sample_rate_hz = info.SampleRate;
out.subcarrier_spacing_hz = info.SampleRate / n;
out.fft_size = n;
out.cp_length = cp;
out.gi_us = cfg.GuardInterval;
out.field_indices_matlab_inclusive = indices.HELTF;
out.bin_offsets = k;
out.active_fft_indices_matlab = bins;
out.pilot_bin_offsets = k(info.PilotIndices);
out.pilots = signs;
out.fft_scale = scale;
out.complex_layout = 'last dimension real, imaginary';
out.iq = pairs(samples);
out.fft_centered = pairs(spectrum);
out.demodulated = pairs(demod);
out.ls_flat = pairs(channel);
out.complex_gain = pairs(gain);
out.ls_complex = pairs(complexChannel);

% One JSON field per line. No timestamps, random payloads or machine paths.
keys = fieldnames(out);
lines = cell(size(keys));
for i = 1:numel(keys)
    key = keys{i};
    lines{i} = ['  ' jsonencode(key) ': ' jsonencode(out.(key))];
end
text = ['{' newline strjoin(lines, [',' newline]) newline '}' newline];
if isfile(outputPath) && strcmp(fileread(outputPath), text)
    disp('HE-LTF reference is unchanged.');
    return;
end
fid = fopen(outputPath, 'w', 'n', 'UTF-8');
assert(fid >= 0, 'Could not open reference output.');
cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
assert(fprintf(fid, '%s', text) == numel(text), 'Incomplete reference output.');
disp('HE-LTF reference written.');
end
