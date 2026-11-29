"""Two-hand mouse: one hand points, the other clicks.

Left click  = thumb-index pinch on the click hand.
Right click = thumb-middle pinch on the click hand.
Drag        = hold the left pinch and move the pointing hand.
"""

import math


class TwoHandMouse:
    def __init__(self, controller,
                 enter: float = 0.22, exit: float = 0.32, sep: float = 0.04,
                 drag_move_px: float = 12.0,
                 click_min_hold_s: float = 0.04,
                 right_max_hold_s: float = 0.7,
                 cooldown_s: float = 0.3):
        self.mouse = controller
        self.enter = enter
        self.exit = exit
        self.sep = sep
        self.drag_move_px = drag_move_px
        self.click_min_hold_s = click_min_hold_s
        self.right_max_hold_s = right_max_hold_s
        self.cooldown_s = cooldown_s

        self.left_down = False
        self.right_down = False
        self.dragging = False
        self.left_start = 0.0
        self.left_origin = None
        self.right_start = 0.0
        self.last_left = -1e9
        self.last_right = -1e9

    # ---------------- state ----------------
    def reset(self) -> None:
        if self.dragging:
            self.mouse.release_left()
        self.dragging = False
        self.left_down = False
        self.right_down = False
        self.left_origin = None

    def on_click_lost(self) -> None:
        self.reset()

    # ---------------- per-frame ----------------
    def update(self, point_stable: str, point_feat, click_feat,
               mapper, frame_w: int, frame_h: int, now: float) -> None:
        if point_feat is not None and point_stable == "POINT":
            self.mouse.move_to(point_feat.tip, mapper, frame_w, frame_h, now)
        else:
            self.mouse.end_move()
        self.mouse.scroll_with(point_stable, point_feat, now)

        if click_feat is None:
            self.on_click_lost()
            return

        left_p = float(click_feat.pinch)
        mid_p = float(click_feat.pinch_mid)

        if self.left_down:
            left_now = left_p < self.exit
        else:
            left_now = (left_p < self.enter
                        and (mid_p > left_p + self.sep or left_p < 0.16))

        right_now = False
        if not left_now and not self.left_down:
            if self.right_down:
                right_now = mid_p < self.exit
            else:
                right_now = (mid_p < self.enter
                             and (left_p > mid_p + self.sep or mid_p < 0.16))

        # left: tap = click, hold + move pointing hand = drag
        if left_now and not self.left_down:
            self.left_down = True
            self.left_start = now
            self.left_origin = self.mouse.cursor
        elif left_now and self.left_down:
            if (not self.dragging and self.left_origin is not None
                    and self.mouse.cursor is not None
                    and math.hypot(self.mouse.cursor[0] - self.left_origin[0],
                                   self.mouse.cursor[1] - self.left_origin[1])
                    >= self.drag_move_px):
                self.mouse.press_left()
                self.dragging = True
        elif not left_now and self.left_down:
            self.left_down = False
            if self.dragging:
                self.mouse.release_left()
                self.dragging = False
            elif (self.left_origin is not None
                  and now - self.left_start >= self.click_min_hold_s
                  and now - self.last_left >= self.cooldown_s):
                self.mouse.left_click()
                self.last_left = now
            self.left_origin = None

        # right: thumb-middle tap
        if right_now and not self.right_down:
            self.right_down = True
            self.right_start = now
        elif not right_now and self.right_down:
            self.right_down = False
            if (now - self.right_start <= self.right_max_hold_s
                    and now - self.last_right >= self.cooldown_s
                    and self.mouse.cursor is not None):
                self.mouse.right_click()
                self.last_right = now

    def status(self) -> str:
        parts = ["2H"]
        if self.left_down:
            parts.append("L")
        if self.right_down:
            parts.append("R")
        if self.dragging:
            parts.append("DRAG")
        return " ".join(parts)
