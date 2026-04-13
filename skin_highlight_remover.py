import os
import torch
import numpy as np
import cv2


class SkinHighlightRemover:
    """Blur-brush style highlight remover.
    Detects highlight spots/lines on body skin, then blurs them
    into surrounding skin - like using a blur brush in Clip Studio."""

    ANIME_CASCADE_PATH = os.path.join(os.path.dirname(__file__), "lbpcascade_animeface.xml")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "local_contrast": ("INT", {
                    "default": 25,
                    "min": 5,
                    "max": 80,
                    "step": 5,
                    "tooltip": "How much brighter than surroundings = highlight. Lower = catch more highlights."
                }),
                "detect_radius": ("INT", {
                    "default": 15,
                    "min": 5,
                    "max": 50,
                    "step": 5,
                    "tooltip": "Neighborhood size. Larger = catch bigger highlight areas."
                }),
                "blur_strength": ("INT", {
                    "default": 15,
                    "min": 3,
                    "max": 50,
                    "step": 2,
                    "tooltip": "Blur brush size. Larger = stronger blending into skin."
                }),
                "mask_expand": ("INT", {
                    "default": 3,
                    "min": 0,
                    "max": 20,
                    "step": 1,
                    "tooltip": "Expand detected highlight area by pixels."
                }),
                "strength": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.1,
                    "tooltip": "Overall effect strength. 1.0 = full blur, 0.5 = half blend."
                }),
                "skin_mode": (["anime", "realistic", "both"], {
                    "default": "anime",
                }),
                "face_expand": ("FLOAT", {
                    "default": 0.5,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.1,
                    "tooltip": "Face exclusion zone expansion."
                }),
                "lineart_enhance": ("FLOAT", {
                    "default": 0.3,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "tooltip": "Lineart darkening strength. 0 = off, 0.3 = 30% darker. Set to 0 if lines look dirty."
                }),
            },
            "optional": {
                "exclude_mask": ("MASK", {
                    "tooltip": "Optional extra region to exclude."
                }),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "highlight_mask")
    FUNCTION = "process"
    CATEGORY = "image/skin"
    DESCRIPTION = "Blur-brush style: detects highlight spots/lines on body skin and blurs them into surrounding skin color. Like Clip Studio blur brush."

    def _detect_skin(self, hsv, mode):
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        if mode == "realistic":
            mask = (
                ((h >= 0) & (h <= 25) & (s >= 30) & (s <= 200) & (v >= 60))
                | ((h >= 160) & (h <= 180) & (s >= 30) & (s <= 200) & (v >= 60))
            )
        elif mode == "anime":
            # Broad range for anime skin tones
            mask = (
                ((h >= 0) & (h <= 40) & (s >= 8) & (s <= 240) & (v >= 60))
                | ((h >= 150) & (h <= 180) & (s >= 8) & (s <= 240) & (v >= 60))
            )
        else:
            mask = (
                ((h >= 0) & (h <= 40) & (s >= 8) & (s <= 240) & (v >= 50))
                | ((h >= 150) & (h <= 180) & (s >= 8) & (s <= 240) & (v >= 50))
            )
        skin = mask.astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, kernel, iterations=1)
        skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, kernel, iterations=2)
        return skin

    def _detect_highlights(self, hsv, skin_mask, local_contrast, detect_radius):
        """Dual detection: local contrast + white-line detection near skin."""
        v = hsv[:, :, 2].astype(np.float32)
        s = hsv[:, :, 1].astype(np.float32)
        skin_float = (skin_mask > 0).astype(np.float32)

        # === Method 1: Local contrast (catches subtle highlights ON skin) ===
        v_skin = v * skin_float
        kernel_size = detect_radius * 2 + 1
        local_sum = cv2.GaussianBlur(v_skin, (kernel_size, kernel_size), 0)
        local_count = cv2.GaussianBlur(skin_float, (kernel_size, kernel_size), 0)
        local_count = np.maximum(local_count, 0.001)
        local_avg = local_sum / local_count

        diff = v - local_avg
        half_thresh = max(local_contrast * 0.5, 1)
        intensity1 = np.clip((diff - half_thresh) / half_thresh, 0, 1)
        intensity1 = intensity1 * skin_float

        # === Method 2: White highlight lines NEAR skin ===
        # These are very bright (V>200) and very desaturated (S<60) pixels
        # that are adjacent to skin but not detected as skin themselves
        # Expand skin mask to include nearby pixels
        expand_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        skin_expanded = cv2.dilate(skin_mask, expand_kernel, iterations=1)
        near_skin = (skin_expanded > 0).astype(np.float32)

        # Detect white/bright pixels near skin (aggressive)
        white_highlight = np.clip((v - 150) / 30, 0, 1) * np.clip((120 - s) / 80, 0, 1)
        intensity2 = white_highlight * near_skin

        # Catch highlight lines ON skin (bright + lower saturation than surroundings)
        on_skin_highlight = np.clip((v - 140) / 40, 0, 1) * np.clip((140 - s) / 80, 0, 1)
        intensity3 = on_skin_highlight * skin_float

        # === Method 3: Saturation-drop detection ===
        # Highlights cause saturation to drop compared to surrounding skin
        s_skin = s * skin_float
        s_local_sum = cv2.GaussianBlur(s_skin, (kernel_size, kernel_size), 0)
        s_local_count = cv2.GaussianBlur(skin_float, (kernel_size, kernel_size), 0)
        s_local_count = np.maximum(s_local_count, 0.001)
        s_local_avg = s_local_sum / s_local_count
        s_drop = s_local_avg - s  # positive = pixel less saturated than neighbors
        intensity4 = np.clip(s_drop / 40, 0, 1) * skin_float * np.clip((v - 120) / 60, 0, 1)

        # Combine all methods (take maximum)
        intensity = np.maximum(np.maximum(np.maximum(intensity1, intensity2), intensity3), intensity4)

        # Minimal smoothing
        intensity = cv2.GaussianBlur(intensity, (3, 3), 0)

        return intensity

    def _detect_faces(self, img_rgb, face_expand):
        h_img, w_img = img_rgb.shape[:2]
        face_mask = np.zeros((h_img, w_img), dtype=np.float32)
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        gray_eq = cv2.equalizeHist(gray)

        faces = ()

        # Anime face cascade
        if os.path.exists(self.ANIME_CASCADE_PATH):
            cascade = cv2.CascadeClassifier(self.ANIME_CASCADE_PATH)
            if not cascade.empty():
                faces = cascade.detectMultiScale(
                    gray_eq, scaleFactor=1.05, minNeighbors=3,
                    minSize=(int(w_img * 0.04), int(h_img * 0.04))
                )

        # Standard Haar fallback
        if len(faces) == 0:
            haar_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            cascade = cv2.CascadeClassifier(haar_path)
            faces = cascade.detectMultiScale(
                gray_eq, scaleFactor=1.05, minNeighbors=2,
                minSize=(int(w_img * 0.04), int(h_img * 0.04))
            )

        # Lenient anime fallback
        if len(faces) == 0 and os.path.exists(self.ANIME_CASCADE_PATH):
            cascade = cv2.CascadeClassifier(self.ANIME_CASCADE_PATH)
            if not cascade.empty():
                faces = cascade.detectMultiScale(
                    gray_eq, scaleFactor=1.02, minNeighbors=1,
                    minSize=(int(w_img * 0.03), int(h_img * 0.03))
                )

        for (x, y, fw, fh) in faces:
            cx, cy = x + fw // 2, y + fh // 2
            new_w = int(fw * (1 + face_expand))
            new_h = int(fh * (1 + face_expand))
            x1 = max(0, cx - new_w // 2)
            y1 = max(0, cy - new_h // 2)
            x2 = min(w_img, cx + new_w // 2)
            y2 = min(h_img, cy + new_h // 2)
            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            axes = ((x2 - x1) // 2, (y2 - y1) // 2)
            temp = np.zeros((h_img, w_img), dtype=np.uint8)
            cv2.ellipse(temp, center, axes, 0, 0, 360, 255, -1)
            face_mask = np.maximum(face_mask, temp.astype(np.float32) / 255.0)

        if np.any(face_mask > 0):
            face_mask = cv2.GaussianBlur(face_mask, (41, 41), 0)
            face_mask = np.clip(face_mask * 1.3, 0, 1)

        return face_mask

    def process(self, image, local_contrast, detect_radius, blur_strength,
                mask_expand, strength, skin_mode, face_expand, lineart_enhance,
                exclude_mask=None):
        results = []
        masks = []

        for i in range(image.shape[0]):
            img_np = (image[i].cpu().numpy() * 255).astype(np.uint8)
            h_img, w_img = img_np.shape[:2]
            hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)

            # 1. Detect skin
            skin_mask = self._detect_skin(hsv, skin_mode)

            # 2. Detect highlights (local contrast + white lines)
            hl_intensity = self._detect_highlights(
                hsv, skin_mask, local_contrast, detect_radius
            )

            # 3. AI face exclusion
            face_mask = self._detect_faces(img_np, face_expand)
            hl_intensity = hl_intensity * (1.0 - face_mask)

            # 4. Optional exclusion mask
            if exclude_mask is not None:
                if len(exclude_mask.shape) == 3:
                    ex = exclude_mask[i].cpu().numpy()
                else:
                    ex = exclude_mask.cpu().numpy()
                ex_resized = cv2.resize(ex.astype(np.float32), (w_img, h_img))
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
                ex_dilated = cv2.dilate(ex_resized, kernel, iterations=1)
                hl_intensity = hl_intensity * (1.0 - np.clip(ex_dilated, 0, 1))

            # 5. Detect lineart (dark lines) and EXCLUDE from mask
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY).astype(np.float32)
            # Lineart = pixels significantly DARKER than their local neighborhood
            local_bright = cv2.GaussianBlur(gray, (21, 21), 0)
            darkness = local_bright - gray  # positive = darker than surroundings
            # Only strong dark lines (continuous lineart, not texture dots)
            lineart_mask = np.clip(darkness / 30, 0, 1)
            # Remove small fragments (dots) - keep only connected lines
            lineart_binary = (lineart_mask > 0.3).astype(np.uint8) * 255
            line_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
            lineart_binary = cv2.morphologyEx(lineart_binary, cv2.MORPH_OPEN, line_kernel, iterations=1)
            lineart_binary = cv2.morphologyEx(lineart_binary, cv2.MORPH_CLOSE, line_kernel, iterations=1)
            # Dilate to protect area around lines
            protect_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            lineart_protected = cv2.dilate(lineart_binary, protect_kernel, iterations=1)
            # Smooth for gradual transition
            edge_mask = cv2.GaussianBlur(lineart_protected.astype(np.float32) / 255.0, (5, 5), 0)
            # Remove lineart from highlight mask
            hl_intensity = hl_intensity * (1.0 - edge_mask)

            # 6. Expand mask slightly to cover highlight edges (but not into lineart or non-skin)
            # ERODE skin mask at edges to prevent bleeding into hair/clothes
            skin_erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            skin_safe = cv2.erode(skin_mask, skin_erode_kernel, iterations=1)
            # Smooth the boundary for gradual transition
            skin_zone_float = cv2.GaussianBlur(
                (skin_safe > 0).astype(np.float32), (7, 7), 0
            )

            if mask_expand > 0:
                kernel = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (mask_expand * 2 + 1, mask_expand * 2 + 1)
                )
                hl_binary = (hl_intensity > 0.1).astype(np.uint8) * 255
                hl_expanded = cv2.dilate(hl_binary, kernel, iterations=1)
                hl_expanded = cv2.GaussianBlur(hl_expanded, (5, 5), 0)
                hl_intensity = np.maximum(hl_intensity, hl_expanded.astype(np.float32) / 255.0)

            # Clip to skin zone (prevents bleeding into hair/clothes/background)
            hl_intensity = hl_intensity * skin_zone_float
            # Re-exclude lineart
            hl_intensity = hl_intensity * (1.0 - edge_mask)

            # 8. Create "blur brushed" version
            # Bilateral filter preserves edges while blending colors
            blur_size = blur_strength | 1  # must be odd
            blurred = cv2.bilateralFilter(img_np, d=blur_size, sigmaColor=75, sigmaSpace=blur_size)

            # Apply multiple passes for stronger blending on intense highlights
            blurred2 = cv2.bilateralFilter(blurred, d=blur_size, sigmaColor=75, sigmaSpace=blur_size)

            # 9. Blend: original where no highlight, blurred where highlight
            original = img_np.astype(np.float64)
            blurred_f = blurred.astype(np.float64)
            blurred2_f = blurred2.astype(np.float64)

            # Use stronger blur for stronger highlights
            blend_target = blurred_f * (1.0 - hl_intensity[:, :, np.newaxis] * 0.5) \
                         + blurred2_f * (hl_intensity[:, :, np.newaxis] * 0.5)

            effect_mask = (hl_intensity * strength)[:, :, np.newaxis]
            result = original * (1.0 - effect_mask) + blend_target * effect_mask

            # 10. Enhance lineart - darken actual line pixels (adjustable)
            if lineart_enhance > 0:
                line_darken = np.clip(darkness / 30, 0, 1)
                line_darken = line_darken * (lineart_binary.astype(np.float32) / 255.0)
                result = result * (1.0 - line_darken[:, :, np.newaxis] * lineart_enhance)

            result = np.clip(result, 0, 255).astype(np.uint8)

            result_tensor = torch.from_numpy(result.astype(np.float32) / 255.0)
            mask_tensor = torch.from_numpy(hl_intensity.astype(np.float32))

            results.append(result_tensor)
            masks.append(mask_tensor)

        return (torch.stack(results), torch.stack(masks))


NODE_CLASS_MAPPINGS = {
    "SkinHighlightRemover": SkinHighlightRemover,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SkinHighlightRemover": "Skin Highlight Remover",
}
