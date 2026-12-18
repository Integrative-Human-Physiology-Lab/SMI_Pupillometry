function iris_tracker()
% IRIS_TRACKER  MAUI-style MATLAB GUI for pupil/iris tracking of eye videos.
% Mirrors the MAUI interface (video display + playback + side panes + per-frame CSV +
% overlay-video export) but tracks the pupil boundary instead of artery walls.
% Open a video, navigate frames, tune the pupil threshold live, Track-All to write a
% per-frame CSV (center, diameter, non-circularity), and export an overlay video.
% Visual inspection first: every frame's fit is drawn so you can judge it by eye.
% Requires MATLAB R2020b + Image Processing Toolbox (Computer Vision Toolbox for export text).

S.vr=[]; S.nframes=0; S.fi=1; S.frame=[]; S.thresh=50; S.vpath='';

f=uifigure('Name','Iris Tracker (MAUI-style)','Position',[80 80 1280 760],'Color',[0.12 0.12 0.14]);
gl=uigridlayout(f,[1 2]); gl.ColumnWidth={300,'1x'}; gl.BackgroundColor=[0.12 0.12 0.14];

p=uipanel(gl); p.Layout.Column=1; p.BackgroundColor=[0.16 0.16 0.19];
pg=uigridlayout(p,[14 1]); pg.RowHeight=repmat({'fit'},1,14); pg.BackgroundColor=[0.16 0.16 0.19];
uilabel(pg,'Text','INPUT','FontWeight','bold','FontColor',[1 1 1]);
uibutton(pg,'Text','+  Open video...','ButtonPushedFcn',@openVideo);
S.file=uilabel(pg,'Text','(no video)','FontColor',[0.7 0.8 1],'WordWrap','on');
uilabel(pg,'Text','PUPIL DETECTION','FontWeight','bold','FontColor',[1 1 1]);
uilabel(pg,'Text','dark threshold','FontColor',[0.85 0.85 0.85]);
S.thsl=uislider(pg,'Limits',[10 120],'Value',50,'ValueChangingFcn',@threshChg);
S.readout=uilabel(pg,'Text','non-circularity: --','FontColor',[0.4 1 0.4],'FontSize',14);
S.readout2=uilabel(pg,'Text','diameter: -- px','FontColor',[1 0.85 0.3],'FontSize',14);
uilabel(pg,'Text','TRACK / OUTPUT','FontWeight','bold','FontColor',[1 1 1]);
uibutton(pg,'Text','Track all frames -> CSV','ButtonPushedFcn',@trackAll);
uibutton(pg,'Text','Export overlay video','ButtonPushedFcn',@exportVideo);
S.status=uilabel(pg,'Text','ready','FontColor',[0.8 0.8 0.8],'WordWrap','on');

rp=uipanel(gl); rp.Layout.Column=2; rp.BackgroundColor=[0.08 0.08 0.1];
rg=uigridlayout(rp,[2 1]); rg.RowHeight={'1x',60}; rg.BackgroundColor=[0.08 0.08 0.1];
S.ax=uiaxes(rg); S.ax.Layout.Row=1; S.ax.XTick=[]; S.ax.YTick=[]; S.ax.Color=[0 0 0];
disableDefaultInteractivity(S.ax);
cp=uigridlayout(rg,[1 5]); cp.Layout.Row=2; cp.ColumnWidth={70,70,70,'1x',150};
cp.BackgroundColor=[0.08 0.08 0.1];
uibutton(cp,'Text','|<','ButtonPushedFcn',@(~,~)gotoFrame(1));
uibutton(cp,'Text','< prev','ButtonPushedFcn',@(~,~)gotoFrame(S.fi-1));
uibutton(cp,'Text','next >','ButtonPushedFcn',@(~,~)gotoFrame(S.fi+1));
S.fsl=uislider(cp,'Limits',[1 2],'Value',1,'ValueChangedFcn',@(o,~)gotoFrame(round(o.Value)));
S.flab=uilabel(cp,'Text','frame -/-','FontColor',[1 1 1]);

    function openVideo(~,~)
        d=getpref('irisTracker','lastdir','C:\Komisaruk_Lab\Studies\Iris Study\iris\RAW');
        if ~isfolder(d), d=pwd; end
        [fn,pa]=uigetfile({'*.mp4;*.avi;*.mov','Video'},'Open eye video',d);
        if isequal(fn,0), return; end
        setpref('irisTracker','lastdir',pa);   % remember this folder for next time (persists across sessions)
        S.vpath=fullfile(pa,fn); S.vr=VideoReader(S.vpath);
        S.nframes=floor(S.vr.Duration*S.vr.FrameRate);
        S.file.Text=fn; S.fsl.Limits=[1 max(2,S.nframes)];
        gotoFrame(1);
    end
    function threshChg(~,e)
        S.thresh=e.Value;
        if ~isempty(S.frame), showFrame(); end
    end
    function gotoFrame(n)
        if isempty(S.vr), return; end
        n=max(1,min(S.nframes,round(n))); S.fi=n;
        S.vr.CurrentTime=(n-1)/S.vr.FrameRate; S.frame=readFrame(S.vr);
        S.fsl.Value=n; S.flab.Text=sprintf('frame %d/%d',n,S.nframes); showFrame();
    end
    function g=togray(fr)
        if size(fr,3)==3, g=rgb2gray(fr); else, g=fr; end
    end
    function [cx,cy,bnd,ell,nc,dia]=detectPupil(fr)
        g=togray(fr);
        % --- glint handling: blacken bright reflections in/near the pupil so they don't notch the edge ---
        rough=g < S.thresh; rough=imopen(rough,strel('disk',5)); rough=bwareaopen(rough,3000);
        rough=imclearborder(rough); rough=imfill(rough,'holes');
        pregion=imdilate(rough,strel('disk',25)); glints=g>200;
        g2=g; g2(glints & pregion)=0;                 % fill glints with pupil-dark
        bw=g2 < S.thresh; bw=imopen(bw,strel('disk',5));
        bw=imclose(bw,strel('disk',10)); bw=bwareaopen(bw,3000);
        bw=imclearborder(bw);   % drop letterbox bars & any region touching the frame edge (pupil is interior)
        bw=imfill(bw,'holes');  % close any remaining interior glint holes
        cc=bwconncomp(bw); cx=NaN; cy=NaN; bnd=[]; ell=[]; nc=NaN; dia=NaN;
        if cc.NumObjects==0, return; end
        rpr=regionprops(cc,'Area','Centroid','MajorAxisLength','MinorAxisLength','Orientation','Circularity');
        areas=[rpr.Area]; circ=[rpr.Circularity];
        score=areas .* (circ>0.5);   % prefer the large AND round blob (the pupil) over irregular dark patches
        if all(score==0), [~,k]=max(areas); else, [~,k]=max(score); end
        if rpr(k).Area<3000, return; end
        cx=rpr(k).Centroid(1); cy=rpr(k).Centroid(2);
        L=labelmatrix(cc); B=bwboundaries(L==k); bnd=B{1};
        r=hypot(bnd(:,2)-cx,bnd(:,1)-cy); nc=100*std(r)/mean(r); dia=rpr(k).MajorAxisLength;
        th=linspace(0,2*pi,100); a=rpr(k).MajorAxisLength/2; b=rpr(k).MinorAxisLength/2;
        phi=-deg2rad(rpr(k).Orientation);
        ex=cx+a*cos(th)*cos(phi)-b*sin(th)*sin(phi);
        ey=cy+a*cos(th)*sin(phi)+b*sin(th)*cos(phi);
        ell=[ex(:) ey(:)];
    end
    function showFrame()
        [cx,cy,bnd,ell,nc,dia]=detectPupil(S.frame);
        imshow(S.frame,'Parent',S.ax); hold(S.ax,'on');
        if ~isempty(bnd), plot(S.ax,bnd(:,2),bnd(:,1),'g-','LineWidth',2); end
        if ~isempty(ell), plot(S.ax,ell(:,1),ell(:,2),'c-','LineWidth',1); end
        if ~isnan(cx), plot(S.ax,cx,cy,'r.','MarkerSize',20); end
        hold(S.ax,'off');
        if isnan(nc), s1='--'; else, s1=sprintf('%.1f',nc); end
        if isnan(dia), s2='--'; else, s2=sprintf('%.0f',dia); end
        S.readout.Text=sprintf('non-circularity: %s %%',s1);
        S.readout2.Text=sprintf('diameter: %s px',s2);
    end
    function trackAll(~,~)
        if isempty(S.vr), return; end
        [fn,pa]=uiputfile('*.csv','Save tracking CSV',strrep(S.vpath,'.mp4','_track.csv'));
        if isequal(fn,0), return; end
        n=S.nframes; T=nan(n,6); S.vr.CurrentTime=0;
        for i=1:n
            if ~hasFrame(S.vr), break; end
            fr=readFrame(S.vr); [cx,cy,~,~,nc,dia]=detectPupil(fr);
            T(i,:)=[i (i-1)/S.vr.FrameRate cx cy dia nc];
            if mod(i,50)==0, S.status.Text=sprintf('tracking %d/%d...',i,n); drawnow; end
        end
        Tt=array2table(T,'VariableNames',{'frame','t_s','cx','cy','diameter_px','noncirc_pct'});
        writetable(Tt,fullfile(pa,fn)); S.status.Text=sprintf('saved %s (%d frames)',fn,n);
        gotoFrame(S.fi);
    end
    function exportVideo(~,~)
        if isempty(S.vr), return; end
        [fn,pa]=uiputfile('*.mp4','Save overlay video',strrep(S.vpath,'.mp4','_overlay.mp4'));
        if isequal(fn,0), return; end
        vo=VideoWriter(fullfile(pa,fn),'MPEG-4'); vo.FrameRate=S.vr.FrameRate; open(vo);
        S.vr.CurrentTime=0; i=0;
        while hasFrame(S.vr)
            i=i+1; fr=readFrame(S.vr); [cx,cy,bnd,~,nc,~]=detectPupil(fr); o=fr;
            if ~isempty(bnd)
                o=insertShape(o,'Line',reshape([bnd(:,2) bnd(:,1)]',1,[]),'Color','green','LineWidth',2);
            end
            if ~isnan(cx), o=insertShape(o,'FilledCircle',[cx cy 5],'Color','red'); end
            o=insertText(o,[20 20],sprintf('f%d  noncirc %.1f%%',i,nc),'FontSize',22,'BoxColor','black','TextColor','yellow');
            writeVideo(vo,o);
            if mod(i,50)==0, S.status.Text=sprintf('exporting %d...',i); drawnow; end
        end
        close(vo); S.status.Text=sprintf('saved overlay %s',fn); gotoFrame(S.fi);
    end
end
