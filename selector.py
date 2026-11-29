import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from pathlib import Path
import shutil

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# AI-felhasználási nyilatkozat:
# A program elkészítése során mesterséges intelligenciát (AI) is igénybe vettem.
# Az AI által generált kódot átnéztem, ellenőriztem, és szükség esetén módosítottam.
# A program működéséért és a végleges kód tartalmáért vállalom a felelősséget.

class ImageSorter:
    def __init__(self, root):
        self.root = root
        self.root.title("Képek kategorizálása")
        self.root.geometry("1100x800")

        self.source_dir = None
        self.man_dir = None
        self.woman_dir = None
        self.unisex_dir = None

        self.images = []
        self.index = 0
        self.current_photo = None

        tk.Button(
            root,
            text="Mappa kiválasztása",
            command=self.select_folder,
            font=("Arial", 12)
        ).pack(pady=10)

        self.counter_label = tk.Label(
            root,
            text="Válassz egy mappát!",
            font=("Arial", 13)
        )
        self.counter_label.pack(pady=5)

        self.image_label = tk.Label(root)
        self.image_label.pack(expand=True, fill="both", padx=20, pady=10)

        # Három kategória gombjai
        button_frame = tk.Frame(root)
        button_frame.pack(pady=20)

        tk.Button(
            button_frame,
            text="← Férfi",
            command=self.move_to_man,
            bg="#4A90E2",
            fg="white",
            font=("Arial", 14, "bold"),
            width=20,
            height=3
        ).grid(row=0, column=0, padx=15)

        tk.Button(
            button_frame,
            text="↓ Unisex",
            command=self.move_to_unisex,
            bg="#777777",
            fg="white",
            font=("Arial", 14, "bold"),
            width=20,
            height=3
        ).grid(row=0, column=1, padx=15)

        tk.Button(
            button_frame,
            text="Nő →",
            command=self.move_to_woman,
            bg="#E879A0",
            fg="white",
            font=("Arial", 14, "bold"),
            width=20,
            height=3
        ).grid(row=0, column=2, padx=15)

        # Billentyűparancsok
        self.root.bind("<Left>", lambda event: self.move_to_man())
        self.root.bind("<Down>", lambda event: self.move_to_unisex())
        self.root.bind("<Right>", lambda event: self.move_to_woman())

    def select_folder(self):
        folder = filedialog.askdirectory(
            title="Válaszd ki a képeket tartalmazó mappát"
        )

        if not folder:
            return

        self.source_dir = Path(folder)

        self.man_dir = self.source_dir / "man"
        self.woman_dir = self.source_dir / "woman"
        self.unisex_dir = self.source_dir / "unisex"

        self.man_dir.mkdir(exist_ok=True)
        self.woman_dir.mkdir(exist_ok=True)
        self.unisex_dir.mkdir(exist_ok=True)

        self.images = sorted([
            p for p in self.source_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
        ])

        self.index = 0

        if not self.images:
            messagebox.showinfo(
                "Nincs kép",
                "Nem található kép a kiválasztott mappában."
            )
            return

        self.show_next_image()

    def show_next_image(self):
        if self.index >= len(self.images):
            self.image_label.config(
                image="",
                text="Minden kép feldolgozva!",
                font=("Arial", 20)
            )
            self.counter_label.config(
                text=f"Kész! {len(self.images)} kép feldolgozva."
            )
            self.current_photo = None
            return

        image_path = self.images[self.index]

        try:
            image = Image.open(image_path)
            image.thumbnail((900, 550))

            self.current_photo = ImageTk.PhotoImage(image)

            self.image_label.config(
                image=self.current_photo,
                text=""
            )

            self.counter_label.config(
                text=f"{self.index + 1} / {len(self.images)} | {image_path.name}"
            )

        except Exception as e:
            print(f"Hiba: {image_path} - {e}")
            self.index += 1
            self.show_next_image()

    def move_image(self, destination):
        if self.index >= len(self.images):
            return

        source = self.images[self.index]
        target = destination / source.name

        if target.exists():
            messagebox.showerror(
                "Fájlütközés",
                f"Már létezik ilyen fájl:\n{target}"
            )
            return

        try:
            shutil.move(str(source), str(target))
            self.index += 1
            self.show_next_image()

        except Exception as e:
            messagebox.showerror("Hiba", str(e))

    def move_to_man(self):
        if self.man_dir:
            self.move_image(self.man_dir)

    def move_to_unisex(self):
        if self.unisex_dir:
            self.move_image(self.unisex_dir)

    def move_to_woman(self):
        if self.woman_dir:
            self.move_image(self.woman_dir)


if __name__ == "__main__":
    root = tk.Tk()
    app = ImageSorter(root)
    root.mainloop()
