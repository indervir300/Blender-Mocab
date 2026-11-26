// Shared by worker.js and the main-thread fallback: flatten MediaPipe results into typed arrays.
(function (root) {
  function packPose(r) {
    const s = r.landmarks && r.landmarks[0], w = r.worldLandmarks && r.worldLandmarks[0];
    if (!s || !w) return null;
    const scr = new Float32Array(33 * 4), wld = new Float32Array(99);
    for (let i = 0; i < 33; i++) {
      scr[i * 4] = s[i].x; scr[i * 4 + 1] = s[i].y; scr[i * 4 + 2] = s[i].z;
      scr[i * 4 + 3] = s[i].visibility === undefined ? 1 : s[i].visibility;
      wld[i * 3] = w[i].x; wld[i * 3 + 1] = w[i].y; wld[i * 3 + 2] = w[i].z;
    }
    return { scr, wld };
  }

  function packHands(r) {
    const out = [];
    const lm = r.landmarks || [], wl = r.worldLandmarks || [], hd = r.handedness || r.handednesses || [];
    for (let k = 0; k < lm.length; k++) {
      const scr = new Float32Array(63), wld = new Float32Array(63), src = wl[k] || lm[k];
      for (let j = 0; j < 21; j++) {
        scr[j * 3] = lm[k][j].x; scr[j * 3 + 1] = lm[k][j].y; scr[j * 3 + 2] = lm[k][j].z;
        wld[j * 3] = src[j].x; wld[j * 3 + 1] = src[j].y; wld[j * 3 + 2] = src[j].z;
      }
      const c = hd[k] && hd[k][0];
      out.push({ scr, wld, label: c ? c.categoryName : "", score: c ? c.score : 0 });
    }
    return out;
  }

  function packFace(r) {
    const lms = r.faceLandmarks && r.faceLandmarks[0];
    const mat = r.facialTransformationMatrixes && r.facialTransformationMatrixes[0];
    if (!lms || !mat) return null;
    const pts = new Float32Array(lms.length * 2);
    for (let i = 0; i < lms.length; i++) { pts[i * 2] = lms[i].x; pts[i * 2 + 1] = lms[i].y; }
    const bs = r.faceBlendshapes && r.faceBlendshapes[0];
    const names = [], scores = [];
    if (bs && bs.categories) for (const c of bs.categories) {
      if (c.categoryName === "_neutral") continue;
      names.push(c.categoryName); scores.push(c.score);
    }
    return { pts, m: Array.from(mat.data), names, scores };
  }

  function taskOptions(kind, model, delegate) {
    const base = { baseOptions: { modelAssetPath: model, delegate }, runningMode: "VIDEO" };
    if (kind === "pose") return Object.assign(base, { numPoses: 1, minPoseDetectionConfidence: 0.5, minPosePresenceConfidence: 0.5, minTrackingConfidence: 0.5 });
    if (kind === "hand") return Object.assign(base, { numHands: 2, minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5 });
    return Object.assign(base, { numFaces: 1, minFaceDetectionConfidence: 0.4, minFacePresenceConfidence: 0.4, minTrackingConfidence: 0.4, outputFacialTransformationMatrixes: true, outputFaceBlendshapes: true });
  }

  root.MocapPack = { packPose, packHands, packFace, taskOptions, pack: { pose: packPose, hand: packHands, face: packFace } };
})(typeof self !== "undefined" ? self : window);
