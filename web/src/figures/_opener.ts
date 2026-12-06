/**
 * A chapter opener's picture (src/openers.ts draws it when the page is built). Its motion is a CSS loop, which home.css
 * runs only while the picture carries `.on`: this sets `.on` while the picture is well inside the window and the tab is
 * showing, and takes it off otherwise, so a loop stops off screen. Each loop starts from the picture as it stands, so
 * setting `.on` changes nothing on screen. Under reduced motion there is no motion to run, and nothing is watched.
 * Each chapter's figures/opener-*.ts is this.
 */
import { reduced, shown } from "./lib";

export default function opener(root: HTMLElement) {
  if (reduced()) return;
  shown(root, (on) => root.classList.toggle("on", on), "-12% 0px");
}
