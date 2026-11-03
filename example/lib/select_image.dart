import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';

const List<String> list = ['30', '15', '8', '4', '2'];

class SelectImage extends StatefulWidget {
  const SelectImage({super.key});

  @override
  State<SelectImage> createState() => _SelectImageState();
}

class _SelectImageState extends State<SelectImage> {
  final ImagePicker picker = ImagePicker();
  final List<String> selectedImage = [];
  int imageWidth = 0;
  int imageHeight = 0;
  String fps = list[2];
  bool _picking = false;

  Future<void> _pickImage(ImageSource source) async {
    if (_picking) return;
    setState(() => _picking = true);
    try {
      final value = await picker.pickImage(
        source: source,
        maxWidth: source == ImageSource.camera ? 320 : null,
      );
      if (value == null || !mounted) return;
      final decodedImage = await decodeImageFromList(await value.readAsBytes());
      try {
        if (!mounted) return;
        setState(() {
          selectedImage.add(value.path);
          imageHeight = decodedImage.height;
          imageWidth = decodedImage.width;
        });
      } finally {
        decodedImage.dispose();
      }
    } catch (error) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Could not select the image: $error')),
      );
    } finally {
      if (mounted) setState(() => _picking = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: SafeArea(
        child: Column(
          children: [
            Expanded(
              flex: 2,
              child: Center(
                child: Text(selectedImage.isEmpty
                    ? 'image not yet selected'
                    : selectedImage.join(',')),
              ),
            ),
            Expanded(
              child: Center(
                child: ElevatedButton(
                  onPressed:
                      _picking ? null : () => _pickImage(ImageSource.gallery),
                  child: const Text('gallery'),
                ),
              ),
            ),
            Expanded(
              child: Center(
                child: ElevatedButton(
                  onPressed:
                      _picking ? null : () => _pickImage(ImageSource.camera),
                  child: const Text('camera'),
                ),
              ),
            ),
            // Row(
            //   mainAxisAlignment: MainAxisAlignment.spaceAround,
            //   children: [
            //     const Text('frames processing rate per second'),
            //     dropdown(),
            //   ],
            // ),
            Expanded(
              child: Center(
                child: ElevatedButton(
                  onPressed: selectedImage.isEmpty || _picking
                      ? null
                      : () => Navigator.of(context).pushNamed(
                            '/matching',
                            arguments: <String, dynamic>{
                              'imgUrls': List<String>.of(selectedImage),
                              'height': imageHeight,
                              'width': imageWidth,
                              'fps': int.parse(fps),
                            },
                          ),
                  child: const Text('next'),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget dropdown() {
    return DropdownButton<String>(
      value: fps,
      icon: const Icon(Icons.arrow_downward),
      elevation: 16,
      style: const TextStyle(color: Colors.deepPurple),
      underline: Container(height: 2, color: Colors.deepPurpleAccent),
      onChanged: (String? value) {
        if (value != null) setState(() => fps = value);
      },
      items: list.map<DropdownMenuItem<String>>((String value) {
        return DropdownMenuItem<String>(value: value, child: Text(value));
      }).toList(),
    );
  }
}
