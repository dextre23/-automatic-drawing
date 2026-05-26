import cv2
import numpy as np
import mss


class ImageProcessor:
    def capture_region(self, x, y, w, h):
        with mss.mss() as sct:
            monitor = {"left": x, "top": y, "width": w, "height": h}
            img = sct.grab(monitor)
            img = np.array(img)
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            return img

    def load_pdf_page(self, pdf_path, page_number=0, dpi=200):
        import fitz
        doc = fitz.open(pdf_path)
        if page_number >= len(doc):
            page_number = len(doc) - 1
        page = doc[page_number]
        zoom = dpi / 72
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, pix.n
        )
        doc.close()
        if pix.n == 4:
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
        elif pix.n == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        elif pix.n == 1:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return img

    def load_image_file(self, image_path):
        img_array = np.fromfile(image_path, dtype=np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")
        return img

    def upscale(self, image, factor):
        if factor <= 1:
            return image
        h, w = image.shape[:2]
        return cv2.resize(image, (w * factor, h * factor), interpolation=cv2.INTER_CUBIC)

    def to_gray(self, image):
        if len(image.shape) == 2:
            return image
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    def invert_if(self, gray, do_invert):
        if do_invert:
            return cv2.bitwise_not(gray)
        return gray

    def sharpen_gray(self, gray, intensity):
        if intensity <= 0:
            return gray
        blurred = cv2.GaussianBlur(gray, (0, 0), intensity * 0.5 + 1.0)
        sharpened = cv2.addWeighted(gray, 1.0 + intensity * 0.2, blurred, -intensity * 0.2, 0)
        return sharpened

    def thin_binary(self, binary):
        try:
            return cv2.ximgproc.thinning(binary)
        except AttributeError:
            pass
        skeleton = np.zeros_like(binary)
        temp = binary.copy()
        kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        while True:
            eroded = cv2.erode(temp, kernel)
            if cv2.countNonZero(eroded) == 0:
                skeleton = cv2.bitwise_or(skeleton, temp)
                break
            temp2 = cv2.dilate(eroded, kernel)
            sk = cv2.subtract(temp, temp2)
            skeleton = cv2.bitwise_or(skeleton, sk)
            temp = eroded
        return skeleton

    @staticmethod
    def auto_canny_thresholds(gray, sigma=0.33):
        med = np.median(gray)
        low = max(10, int(med * (1.0 - sigma)))
        high = min(255, int(med * (1.0 + sigma)))
        return low, high

    def apply_flow_alignment(self, gray, strength):
        """
        Apply global flow alignment to enhance edges along the dominant orientation.
        strength: 0-10, where 0 means no alignment, 10 means strong alignment.
        """
        if strength <= 0:
            return gray
        # Compute gradients
        Ix = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        Iy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        # Compute structure tensor components (smoothed with a Gaussian)
        # We use a small Gaussian to avoid noise
        Ix2 = cv2.GaussianBlur(Ix*Ix, (3, 3), 0.5)
        Iy2 = cv2.GaussianBlur(Iy*Iy, (3, 3), 0.5)
        Ixy = cv2.GaussianBlur(Ix*Iy, (3, 3), 0.5)
        # Average over the whole image to get global tensor
        Ix2_avg = np.mean(Ix2)
        Iy2_avg = np.mean(Iy2)
        Ixy_avg = np.mean(Ixy)
        # Compute eigenvalues and eigenvectors of the tensor [[Ix2_avg, Ixy_avg], [Ixy_avg, Iy2_avg]]
        # The eigenvalues are given by:
        #   lambda = (trace ± sqrt(trace^2 - 4*det)) / 2
        trace = Ix2_avg + Iy2_avg
        det = Ix2_avg * Iy2_avg - Ixy_avg * Ixy_avg
        # Avoid negative det due to noise
        if det < 0:
            det = 0
        # Eigenvalues
        lambda1 = (trace + np.sqrt(trace*trace - 4*det)) / 2
        lambda2 = (trace - np.sqrt(trace*trace - 4*det)) / 2
        # Eigenvector for lambda2 (smallest eigenvalue) corresponds to the direction of least change (along edges)
        # Solve: [[Ix2_avg - lambda2, Ixy_avg], [Ixy_avg, Iy2_avg - lambda2]] * v = 0
        # We can take v = [ -Ixy_avg, Ix2_avg - lambda2 ] (if not zero)
        vx = -Ixy_avg
        vy = Ix2_avg - lambda2
        norm = np.sqrt(vx*vx + vy*vy)
        if norm < 1e-6:
            # If the tensor is isotropic, return original
            return gray
        vx /= norm
        vy /= norm
        # Angle of the eigenvector
        theta = np.arctan2(vy, vx)
        # We want to elongate the Gaussian in the direction of the eigenvector (along edges)
        # Base sigma from strength
        base_sigma = strength * 0.5 + 0.5  # ranges from 0.5 to 5.5
        # Anisotropy: major axis along the eigenvector, minor axis perpendicular
        # We'll make the major axis longer by a factor of (1 + strength/5.0) and minor shorter by (1 - strength/10.0)
        # But keep minimum sigma of 0.5
        major_sigma = base_sigma * (1.0 + strength / 5.0)
        minor_sigma = base_sigma * (1.0 - strength / 10.0)
        if minor_sigma < 0.5:
            minor_sigma = 0.5
        # Create a rotation matrix
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        # We'll apply the anisotropic blur by:
        # 1. Rotate the image by -theta
        # 2. Apply Gaussian blur with different sigmas in x and y (major in x, minor in y after rotation)
        # 3. Rotate back by theta
        h, w = gray.shape
        # Center of the image
        center = (w // 2, h // 2)
        # Rotation matrix for -theta
        M1 = cv2.getRotationMatrix2D(center, np.degrees(-theta), 1.0)
        # Rotate the image
        rotated = cv2.warpAffine(gray, M1, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        # Apply Gaussian blur with sigmas: major in x, minor in y
        blurred = cv2.GaussianBlur(rotated, (0, 0), sigmaX=major_sigma, sigmaY=minor_sigma)
        # Rotate back by theta
        M2 = cv2.getRotationMatrix2D(center, np.degrees(theta), 1.0)
        result = cv2.warpAffine(blurred, M2, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        return result

    def preprocess_pipeline(self, image, invert=False, sharpen=0, upscale_factor=1, bilateral=0, flow_strength=0):
        img = self.upscale(image, upscale_factor)
        gray = self.to_gray(img)
        gray = self.invert_if(gray, invert)
        if flow_strength > 0:
            gray = self.apply_flow_alignment(gray, flow_strength)
        if sharpen > 0:
            gray = self.sharpen_gray(gray, sharpen)
        if bilateral > 0:
            d = min(bilateral + 3, 31)  # diameter, capped at 31
            if d % 2 == 0:
                d += 1
            sigma = max(1, bilateral // 2)
            gray = cv2.bilateralFilter(gray, d, sigma, sigma)
        return gray

    def preprocess_base(self, image, blur=3):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        k = blur * 2 + 1
        blurred = cv2.GaussianBlur(gray, (k, k), blur * 0.3 + 0.5)
        return blurred

    def get_edges(self, image, low_thresh=50, high_thresh=150, blur=3, clean=0, thin=False, auto_thresh=False, merge_edges=0, adaptive=False, single_line=False):
        if len(image.shape) == 3:
            processed = self.preprocess_base(image, blur)
        else:
            k = blur * 2 + 1
            processed = cv2.GaussianBlur(image, (k, k), blur * 0.3 + 0.5)
        if adaptive:
            block = 11 + 2 * (blur // 2)
            block = block if block % 2 == 1 else block + 1
            edges = cv2.adaptiveThreshold(processed, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, 2)
        elif auto_thresh:
            low_thresh, high_thresh = self.auto_canny_thresholds(processed)
            edges = cv2.Canny(processed, low_thresh, high_thresh)
        else:
            edges = cv2.Canny(processed, low_thresh, high_thresh)
        if clean > 0:
            k = clean * 2 + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
            if clean > 1:
                kernel2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (1, 1))
                edges = cv2.morphologyEx(edges, cv2.MORPH_OPEN, kernel2)
        if single_line:
            k = 3
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
            edges = cv2.dilate(edges, kernel, iterations=1)
            edges = self.thin_binary(edges)
        elif thin:
            edges = self.thin_binary(edges)
        if merge_edges > 0:
            k = merge_edges * 2 + 3
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
            edges = cv2.morphologyEx(edges, cv2.MORPH_OPEN, kernel)
        return edges

    @staticmethod
    def _compute_depth(hierarchy, idx):
        depth = 0
        parent = hierarchy[idx][3]
        while parent != -1:
            depth += 1
            idx = parent
            parent = hierarchy[idx][3]
        return depth

    def get_contours(self, image, low_thresh=50, high_thresh=150, min_area=1, detail=1.0, blur=3, clean=0, thin=False, auto_thresh=False, merge_edges=0, adaptive=False, max_contours=0, single_line=False):
        edges = self.get_edges(image, low_thresh, high_thresh, blur, clean, thin=thin, auto_thresh=auto_thresh, merge_edges=merge_edges, adaptive=adaptive, single_line=single_line)
        hierarchy = None
        if single_line:
            contours, _ = cv2.findContours(
                edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
            )
        else:
            contours, hierarchy = cv2.findContours(
                edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE
            )
        if min_area > 1:
            contours = [c for c in contours if cv2.contourArea(c) >= min_area]
        if max_contours > 0 and len(contours) > max_contours:
            contours = sorted(contours, key=cv2.contourArea, reverse=True)[:max_contours]
        if hierarchy is not None and contours:
            hierarchy = hierarchy[0]
            depths = [self._compute_depth(hierarchy, i) for i in range(len(contours))]
            pairs = list(zip(contours, depths))
            pairs.sort(key=lambda x: (x[1], -cv2.contourArea(x[0])))
            contours = [c for c, _ in pairs]
        if detail > 0:
            eps = detail * 0.001
            simplified = []
            for c in contours:
                peri = cv2.arcLength(c, True)
                c2 = cv2.approxPolyDP(c, max(eps * peri, 0.1), True)
                if len(c2) >= 3:
                    simplified.append(c2)
            contours = simplified
        return contours, edges

    def get_outer_contours(self, image, low_thresh=50, high_thresh=150, min_area=1, detail=1.0, blur=3, clean=0, thin=False, auto_thresh=False, merge_edges=0, adaptive=False):
        edges = self.get_edges(image, low_thresh, high_thresh, blur, clean, thin=thin, auto_thresh=auto_thresh, merge_edges=merge_edges, adaptive=adaptive)
        contours, _ = cv2.findContours(
            edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        contours = [c for c in contours if cv2.contourArea(c) >= min_area]
        if detail > 0:
            eps = detail * 0.001
            simplified = []
            for c in contours:
                peri = cv2.arcLength(c, True)
                c2 = cv2.approxPolyDP(c, max(eps * peri, 0.3), True)
                if len(c2) >= 3:
                    simplified.append(c2)
            contours = simplified
        return contours, edges

    def get_contour_image(self, image, low_thresh=50, high_thresh=150, blur=3, clean=0, thin=False, auto_thresh=False, merge_edges=False):
        edges = self.get_edges(image, low_thresh, high_thresh, blur, clean, thin=thin, auto_thresh=auto_thresh, merge_edges=merge_edges)
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    def get_ai_edges(self, ai_sketch_gray, threshold=128, thin=False, clean=0, auto_thresh=False):
        if auto_thresh:
            edges = cv2.adaptiveThreshold(ai_sketch_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 4)
        else:
            _, edges = cv2.threshold(ai_sketch_gray, threshold, 255, cv2.THRESH_BINARY)
        if thin:
            edges = self.thin_binary(edges)
        if clean > 0:
            k = clean * 2 + 3
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
            if clean > 3:
                kernel2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                edges = cv2.morphologyEx(edges, cv2.MORPH_OPEN, kernel2)
        return edges

    def get_ai_contours(self, ai_sketch_gray, threshold=128, min_area=1, detail=1.0, thin=False, clean=0, auto_thresh=False):
        edges = self.get_ai_edges(ai_sketch_gray, threshold, thin=thin, clean=clean, auto_thresh=auto_thresh)
        contours, hierarchy = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
        if hierarchy is not None:
            hierarchy = hierarchy[0]
            depths = [self._compute_depth(hierarchy, i) for i in range(len(contours))]
            pairs = list(zip(contours, depths))
            pairs.sort(key=lambda x: (x[1], -cv2.contourArea(x[0])))
            contours = [c for c, _ in pairs]
        contours = [c for c in contours if cv2.contourArea(c) >= min_area]
        if detail > 0:
            eps = detail * 0.001
            simplified = []
            for c in contours:
                peri = cv2.arcLength(c, True)
                c2 = cv2.approxPolyDP(c, max(eps * peri, 0.1), True)
                if len(c2) >= 3:
                    simplified.append(c2)
            contours = simplified
        return contours, edges
