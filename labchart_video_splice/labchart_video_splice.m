
% Load Synch File
filterspec = '*.mat';
msg_load_spliced_data_std = 'Pick .mat sync file.';
[infile,pathname] = uigetfile(filterspec,msg_load_spliced_data_std);
if infile == 0
    return;
end
infile_pathname = [pathname infile];
sync_data_std = load(infile_pathname);

% Load spliced data
filterspec = '*.mat';
msg_load_spliced_data_std = 'Pick .mat file you want the video for (standard format).';
[infile,pathname] = uigetfile(filterspec,msg_load_spliced_data_std);
if infile == 0
    return;
end
infile_pathname = [pathname infile];
spliced_data_std = load(infile_pathname);

%Load video file
[infile,pathname] = uigetfile('*.mp4','Select Video File to splice');

if infile == 0
    return;
end

infile_pathname = [pathname infile];
video_object = VideoReader(infile_pathname);
[audio, video_sr ]= audioread(infile_pathname);

audio1 = audio(:,1); % channel (Left or Right, whichever has signal)
labchart_sr = spliced_data_std.samplerate(1);
audio1_downsamp = resample(audio1,labchart_sr,video_sr);
audio1_downsamp_max = max(audio1_downsamp);
audio1_downsamp_norm = audio1_downsamp/audio1_downsamp_max;
t_audio_downsamp = 0:1/labchart_sr:(length(audio1_downsamp)-1)/labchart_sr;

sync = sync_data_std.data;
sync_max =  max(sync);
sync_norm = sync/sync_max;
t_sync = 0:1/labchart_sr:(length(sync)-1)/labchart_sr;

delay = finddelay(audio1_downsamp,sync);

figure
plot(t_audio_downsamp+delay/labchart_sr, audio1_downsamp_norm)
hold on
plot(t_sync,sync_norm)

delay = finddelay(audio1_downsamp,sync);



