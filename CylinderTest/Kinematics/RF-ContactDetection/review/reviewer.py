import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from touch_next_video_6200 import load_pose

def reviewer_class(helper):
    class Reviewer(helper.EventReviewer):
        def __init__(self, run, meta):
            self.run_dir, self.metadata = run, meta
            self.review_path = run / 'touch_review.csv'
            self.review = pd.read_csv(self.review_path, keep_default_na=False)
            if self.review.empty:
                raise ValueError('Keine Review-Kandidaten vorhanden.')
            self.frames = pd.read_csv(run / 'touch_frame_predictions.csv')
            n = len(self.frames)
            self.pose1, self.pose2 = [load_pose(Path(meta[f'h5_camera{i}']),
                int(meta[f'video_metadata_camera{i}']['frames']), helper).iloc[:n].reset_index(drop=True) for i in (1,2)]
            self.rearing_polygons = [np.asarray(p, np.float32) for p in meta['roi_polygons']]
            self.rearing_margin_px = 20.
            self.rearing_distance = {}
            for camera,(pose,polygon) in enumerate(zip((self.pose1,self.pose2),self.rearing_polygons),1):
                for side,part in helper.PAW_PARTS.items():
                    values = pose[[part+'_x',part+'_y',part+'_likelihood']].to_numpy(float)
                    distances = np.full(n, np.nan)
                    for f in np.flatnonzero(np.isfinite(values).all(axis=1) & (values[:,2] >= .5)):
                        distances[f] = cv2.pointPolygonTest(polygon, tuple(map(float,values[f,:2])), True)
                    self.rearing_distance[(side,camera)] = distances
            self.readers = [helper.VideoReader(Path(meta[f'camera{i}_video'])) for i in (1,2)]
            pending = self.review.manual_verdict.eq('')
            self.index = int(np.flatnonzero(pending)[0]) if pending.any() else 0
            self.frame = int(self.current.start_frame)
            self.selection_start = self.selection_end = None
            self.playing = False
            self.last_tick = time.monotonic()
            self.fps = float(meta['video_metadata_camera1']['fps'])
            self.context_frames = int(round(.5*self.fps))
            self.toast = 'Forest6200; ROI-pcutoff0.5; S/E Grenzen; Entscheidung speichert sofort.'

        def draw_point(self, image, pose, part, frame, color):
            x,y,p = pose.loc[frame,[part+'_x',part+'_y',part+'_likelihood']]
            if np.isfinite([x,y,p]).all() and p >= .5:
                cv2.circle(image,(round(x),round(y)),4,color,-1,cv2.LINE_AA)

        def render(self):
            image = super().render()
            image[89:125] = 0
            row = self.frames.iloc[self.frame]
            raw = bool(row.rearing_roi_left_raw)
            allowed = bool(row.rearing_roi_left_allowed)
            helper.put_text(image,
                f'Forest6200 | ROI p>=0.5 +20px +/-2F | ROI roh:{int(raw)} erlaubt:{int(allowed)} | '
                f'Kontakt L:{int(row.predicted_left)} R:{int(row.predicted_right)}',
                (15,113),.50,(90,235,110))
            return image
    return Reviewer
