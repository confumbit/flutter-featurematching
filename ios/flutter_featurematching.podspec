Pod::Spec.new do |s|
  s.name                  = 'flutter_featurematching'
  s.version               = '2.0.0'
  s.summary               = 'OpenCV feature matching with matched coordinates for Flutter'
  s.description           = <<-DESC
Flutter feature matching using native C++ and OpenCV, with multiple reference images,
matched reference/query feature coordinates, and similarity scores. A fork of
flutter_pixelmatching by Junseo Youn (lowapple), maintained by confumbit.
                       DESC
  s.homepage              = 'https://github.com/confumbit/flutter-featurematching'
  s.license               = { :file => '../LICENSE', :type => 'MIT' }
  s.authors               = { 'confumbit' => 'confumbit@gmail.com', 'lowapple' => 'imyounjs@gmail.com' }
  s.source                = { :path => '.' }
  s.source_files          = 'Classes/**/*'
  s.dependency              'Flutter'
  s.platform              = :ios, '11.0'
  s.ios.deployment_target = '11.0'
  s.swift_version         = '5.0'

  # Flutter.framework does not contain a i386 slice.
  s.pod_target_xcconfig   = {
    'DEFINES_MODULE'      => 'YES', 'EXCLUDED_ARCHS[sdk=iphonesimulator*]' => 'i386',
  }
  s.xcconfig = {
    'CLANG_CXX_LANGUAGE_STANDARD' => 'c++20',
    'OTHER_LDFLAGS' => '-framework opencv2 -all_load'
  }
  # Pixelmatching
  s.dependency              'OpenCV', '4.3.0'
  s.library               = 'c++'
  s.static_framework      = true
  s.module_map            = 'flutter_pixelmatching.modulemap'
end
