// The recording's clock, for every page that plays it. Load this before the page's own script.
//
// Marks and frame times count from the first picture. The browser's `currentTime` counts from the
// file's own zero, and a PickleCam recording's first picture can be up to about a second after it.
// So pages read and set the time through this class, never through `currentTime`.
"use strict";

class VideoClock {
  constructor(video) {
    this.video = video;
    this.first = null; // the first picture's `currentTime`, null (so 0) until the session gives it
  }

  // False until the session has loaded. A mark made before that would be on the wrong clock.
  get ready() {
    return this.first !== null;
  }

  // Seconds from the first picture, never below 0.
  get t() {
    return Math.max(0, this.video.currentTime - this.first);
  }

  set t(t) {
    this.video.currentTime = Math.max(0, t) + this.first;
  }

  // The video's length in seconds from the first picture, or 0 before the browser knows it.
  get duration() {
    return Math.max(0, (this.video.duration || 0) - this.first);
  }
}
