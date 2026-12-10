"""matchshape: show a football team's defensive and midfield lines from sideline video.

Modules, in the order the data flows through them:

    video_io    -> read frames, save sample frames and clips      (step 2)
    detect      -> find people in a frame                         (step 3)
    teams       -> decide which people wear our shirt colour      (step 4)
    homography  -> convert pixel positions to metres on the pitch (step 5)
    lines       -> split our players into defenders/midfielders   (step 6)
    flagging    -> notice when the gap between lines is too big   (step 7)
    drawing     -> draw boxes, lines and the top-down pitch
    pipeline    -> glue: runs one frame through all of the above
"""
