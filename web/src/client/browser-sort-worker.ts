/**
 * The thread the sorting race's browser lane runs on. src/figures/race.ts starts this worker when
 * the race mounts and sends it one lane at a time; each reply is that lane's sort time in
 * milliseconds, or null where this thread has no Float16Array (the page then runs the lane itself).
 */
import { sortTime, type Lane } from "./browser-sort";

const scope = self as unknown as {
  onmessage: ((e: MessageEvent<Lane>) => void) | null;
  postMessage(message: number | null): void;
};

scope.onmessage = (e) => scope.postMessage(sortTime(e.data));
