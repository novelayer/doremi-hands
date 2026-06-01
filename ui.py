from dataclasses import dataclass

import pygame


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def lerp(a, b, t):
    return a + (b - a) * t


def mix(c1, c2, t):
    return (
        int(lerp(c1[0], c2[0], t)),
        int(lerp(c1[1], c2[1], t)),
        int(lerp(c1[2], c2[2], t)),
    )


def lighten(c, n=30):
    return (
        min(255, c[0] + n),
        min(255, c[1] + n),
        min(255, c[2] + n),
    )


def darken(c, n=30):
    return (
        max(0, c[0] - n),
        max(0, c[1] - n),
        max(0, c[2] - n),
    )


def make_font(size, bold=False):
    names = [
        "Apple SD Gothic Neo",
        "AppleGothic",
        "Malgun Gothic",
        "Yu Gothic",
        "Meiryo",
        "Noto Sans CJK KR",
        "Arial Unicode MS",
        "Arial",
    ]

    for name in names:
        try:
            font = pygame.font.SysFont(name, size, bold=bold)
            if font:
                return font
        except Exception:
            continue

    return pygame.font.Font(None, size)


def text_shadow(surface, font, text, color, pos, center=False, offset=(2, 2)):
    text = str(text)

    shadow = font.render(text, True, (0, 0, 0))
    main = font.render(text, True, color)

    if center:
        surface.blit(
            shadow,
            shadow.get_rect(center=(pos[0] + offset[0], pos[1] + offset[1])),
        )
        surface.blit(main, main.get_rect(center=pos))
    else:
        surface.blit(shadow, (pos[0] + offset[0], pos[1] + offset[1]))
        surface.blit(main, pos)


def draw_panel(surface, rect, theme, alpha=220, border=None, radius=18):
    shadow = pygame.Surface((rect.width + 16, rect.height + 16), pygame.SRCALPHA)

    pygame.draw.rect(
        shadow,
        (0, 0, 0, 100),
        pygame.Rect(8, 8, rect.width, rect.height),
        border_radius=radius,
    )

    surface.blit(shadow, (rect.left - 4, rect.top - 4))

    body = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)

    pygame.draw.rect(
        body,
        (*theme["panel"], alpha),
        body.get_rect(),
        border_radius=radius,
    )

    pygame.draw.rect(
        body,
        (*theme["panel2"], 55),
        pygame.Rect(0, 0, rect.width, max(10, rect.height // 3)),
        border_radius=radius,
    )

    surface.blit(body, rect.topleft)
    pygame.draw.rect(surface, border or theme["accent2"], rect, 2, border_radius=radius)


def glow_rect(surface, rect, color, alpha=55, radius=18, inflate=12):
    glow = pygame.Surface(
        (rect.width + inflate * 2, rect.height + inflate * 2),
        pygame.SRCALPHA,
    )

    pygame.draw.rect(
        glow,
        (*color, alpha),
        pygame.Rect(
            inflate // 2,
            inflate // 2,
            rect.width + inflate,
            rect.height + inflate,
        ),
        border_radius=radius,
    )

    surface.blit(glow, (rect.left - inflate, rect.top - inflate))


def draw_gradient_bg(surface, theme, tick):
    width, height = surface.get_size()

    for y in range(0, height, 2):
        t = y / max(1, height - 1)
        color = mix(theme["bg_top"], theme["bg_bottom"], t)
        pygame.draw.rect(surface, color, pygame.Rect(0, y, width, 2))

    effect_surface = pygame.Surface((width, height), pygame.SRCALPHA)

    for i in range(24):
        x = (i * 157 + int(tick * 70)) % width
        y = (i * 61 + int(tick * (80 + i * 3))) % height
        length = 45 + (i % 5) * 18

        pygame.draw.line(
            effect_surface,
            (*theme["accent2"], 24 + (i % 4) * 8),
            (x, y),
            (x - length, y + length // 2),
            1,
        )

    pygame.draw.circle(
        effect_surface,
        (*theme["accent2"], 18),
        (width // 2, height // 3),
        260,
    )

    surface.blit(effect_surface, (0, 0))


def draw_aligned_rows(
    surface,
    label_font,
    value_font,
    rows,
    x_label,
    x_value,
    start_y,
    row_gap,
    label_color,
    value_color,
):
    for i, (label, value) in enumerate(rows):
        y = start_y + i * row_gap

        text_shadow(surface, label_font, label, label_color, (x_label, y))

        value_surf = value_font.render(str(value), True, value_color)
        value_shadow = value_font.render(str(value), True, (0, 0, 0))

        value_rect = value_surf.get_rect(topright=(x_value, y))
        shadow_rect = value_shadow.get_rect(topright=(x_value + 2, y + 2))

        surface.blit(value_shadow, shadow_rect)
        surface.blit(value_surf, value_rect)


@dataclass
class Button:
    text: str
    rect: pygame.Rect
    action: str
    enabled: bool = True
    value_text: str = ""
    align: str = "center"

    def contains(self, pos):
        return self.enabled and self.rect.collidepoint(pos)

    def draw(
        self,
        surface,
        font,
        theme,
        selected=False,
        hand_hover=False,
        mouse_hover=False,
        dwell=0.0,
    ):
        if not self.enabled:
            color = darken(theme["button"], 70)
            border = theme["muted"]
            text_color = theme["muted"]
            value_color = theme["muted"]

        elif selected:
            color = theme["button_sel"]
            border = theme["white"]
            text_color = theme["bg_top"]
            value_color = theme["bg_top"]

        elif hand_hover or mouse_hover:
            color = theme["button_hover"]
            border = theme["perfect"] if hand_hover else theme["accent2"]
            text_color = theme["text"]
            value_color = theme["text"]

        else:
            color = theme["button"]
            border = theme["accent2"]
            text_color = theme["text"]
            value_color = theme["text"]

        active = selected or hand_hover or mouse_hover

        if active:
            glow_rect(surface, self.rect, border, 40, 18, 10)

        pygame.draw.rect(surface, (0, 0, 0), self.rect.move(0, 6), border_radius=16)
        pygame.draw.rect(surface, darken(color, 18), self.rect.move(0, 3), border_radius=16)
        pygame.draw.rect(surface, color, self.rect, border_radius=16)

        highlight = pygame.Surface(
            (self.rect.width, self.rect.height // 2),
            pygame.SRCALPHA,
        )

        pygame.draw.rect(
            highlight,
            (255, 255, 255, 36),
            highlight.get_rect(),
            border_radius=16,
        )

        surface.blit(highlight, self.rect.topleft)

        pygame.draw.rect(
            surface,
            border,
            self.rect,
            3 if active else 2,
            border_radius=16,
        )

        if dwell > 0:
            dwell = clamp(dwell, 0, 1)

            bar_bg = pygame.Rect(
                self.rect.left + 18,
                self.rect.bottom - 10,
                self.rect.width - 36,
                5,
            )

            bar_fg = pygame.Rect(
                bar_bg.left,
                bar_bg.top,
                int(bar_bg.width * dwell),
                bar_bg.height,
            )

            pygame.draw.rect(surface, (0, 0, 0), bar_bg, border_radius=4)
            pygame.draw.rect(surface, theme["perfect"], bar_fg, border_radius=4)

        if self.align == "center":
            text_shadow(
                surface,
                font,
                self.text,
                text_color,
                self.rect.center,
                center=True,
            )

            if selected:
                text_shadow(
                    surface,
                    font,
                    "▶",
                    theme["white"],
                    (self.rect.left - 22, self.rect.centery),
                    center=True,
                )

        else:
            left_x = self.rect.left + 22
            center_y = self.rect.centery

            label_surf = font.render(self.text, True, text_color)
            label_shadow = font.render(self.text, True, (0, 0, 0))

            label_rect = label_surf.get_rect(midleft=(left_x, center_y))
            shadow_rect = label_shadow.get_rect(midleft=(left_x + 2, center_y + 2))

            surface.blit(label_shadow, shadow_rect)
            surface.blit(label_surf, label_rect)

            value_surf = font.render(self.value_text, True, value_color)
            value_shadow = font.render(self.value_text, True, (0, 0, 0))

            value_rect = value_surf.get_rect(midright=(self.rect.right - 22, center_y))
            value_shadow_rect = value_shadow.get_rect(midright=(self.rect.right - 20, center_y + 2))

            surface.blit(value_shadow, value_shadow_rect)
            surface.blit(value_surf, value_rect)